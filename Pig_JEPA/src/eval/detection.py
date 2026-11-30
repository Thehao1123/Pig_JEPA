"""MS-COCO object detection / instance segmentation transfer (Mask R-CNN).

Protocol (paper, Sec. "Downstream Evaluation Details"):
a Mask R-CNN detector with an FPN is built on the pre-trained ViT-Base encoder
(feature maps of blocks 3, 5, 7, 11) and fine-tuned end-to-end on COCO 2017 for
25 epochs with AdamW (lr 1e-4, weight decay 0.1), linear warmup during the first
epoch followed by cosine decay, a global batch size of 16 and stochastic depth
with a maximum drop-path rate of 0.1.  AP^box and AP^mask are reported on
val2017.
"""

import os

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from PIL import Image, ImageDraw, ImageFont

from src.dataset import make_dataset
from src.dataset.coco import COCO_NUM_CLASSES, collate_detection
from src.eval.common import setup_experiment, build_pretrained_encoder, teardown, \
    ShardSampler, gather_object
from src.models import init_detection_model
from src.utils.distributed import is_main_process as is_main
from src.utils.log import AverageMeter
from src.utils.opt.optimzer import get_finetune_optimizer, save_downstream_checkpoint, \
    load_downstream_checkpoint
from src.utils.opt.scaler import get_gradient_scaler
from src.utils.opt.scheduler import get_warmup_cosine_lr_scheduler


def encode_masks(masks: torch.Tensor, threshold: float = 0.5):
    """(N, 1, H, W) soft masks -> COCO RLEs."""
    from pycocotools import mask as coco_mask

    rles = []
    for m in masks:
        binary = np.asfortranarray((m[0].numpy() > threshold).astype(np.uint8))
        rle = coco_mask.encode(binary)
        rle["counts"] = rle["counts"].decode("utf-8")
        rles.append(rle)
    return rles


def _draw_detection_visualization(
    image: torch.Tensor,
    target: dict,
    output: dict,
    dataset,
    save_path: str,
    score_threshold: float,
    draw_ground_truth: bool,
):
    """Save an input image with ground-truth and predicted boxes."""
    pixels = image.detach().cpu().permute(1, 2, 0).numpy()
    canvas = Image.fromarray(np.uint8(np.clip(pixels * 255.0, 0, 255))).convert("RGBA")
    width, height = canvas.size
    line_width = max(4, round(min(width, height) / 240))
    font_size = max(30, min(42, round(min(width, height) / 40)))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    draw = ImageDraw.Draw(canvas)
    placed_labels = []
    label_margin = max(6, font_size // 5)

    def category_name(label):
        category_id = dataset.category_id_for_label(int(label))
        category = dataset.coco.cats.get(category_id, {}) if category_id is not None else {}
        return category.get("name", str(label))

    def draw_label(text, box, color):
        text_bounds = draw.textbbox((0, 0), text, font=font, stroke_width=1)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        tag_width = text_width + 2 * label_margin
        tag_height = text_height + 2 * label_margin
        x0, y0, x1, y1 = box
        candidate_x = [
            round(x0),
            round(x1 - tag_width),
            0,
            max(0, width - tag_width),
        ]
        candidate_y = [
            round(y0 - tag_height - 4),
            round(y1 + 4),
            round(y0 + 4),
            round(y1 - tag_height - 4),
        ]
        candidates = [
            (x, y)
            for y in candidate_y
            for x in candidate_x
        ]
        candidates.extend(
            (x, y)
            for y in range(0, max(1, height - tag_height + 1), tag_height + 4)
            for x in candidate_x
        )
        for x, y in candidates:
            x = min(max(0, x), max(0, width - tag_width))
            y = min(max(0, y), max(0, height - tag_height))
            rect = (x, y, x + tag_width, y + tag_height)
            if all(
                rect[2] <= old[0] or rect[0] >= old[2]
                or rect[3] <= old[1] or rect[1] >= old[3]
                for old in placed_labels
            ):
                placed_labels.append(rect)
                draw.rounded_rectangle(rect, radius=label_margin // 2, fill=(0, 0, 0, 220))
                draw.text(
                    (x + label_margin, y + label_margin - text_bounds[1]),
                    text,
                    font=font,
                    fill=color,
                    stroke_width=1,
                    stroke_fill=(0, 0, 0, 255),
                )
                return

    if draw_ground_truth:
        boxes = target["boxes"].detach().cpu().tolist()
        labels = target["labels"].detach().cpu().tolist()
        for box, label in zip(boxes, labels):
            draw.rectangle(box, outline=(255, 215, 0, 255), width=max(2, line_width // 2))
            draw_label(f"GT: {category_name(label)}", box, (255, 230, 80, 255))

    boxes = output["boxes"].detach().float().cpu()
    scores = output["scores"].detach().float().cpu()
    labels = output["labels"].detach().cpu()
    for box, score, label in zip(boxes, scores, labels):
        if float(score) < score_threshold:
            continue
        coords = box.tolist()
        draw.rectangle(coords, outline=(0, 255, 96, 255), width=line_width)
        text = f"{category_name(label)} {float(score):.0%}"
        draw_label(text, coords, (120, 255, 150, 255))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.convert("RGB").save(save_path)


def _box_precision_recall(coco, predictions, score_threshold, iou_threshold):
    """Compute class-aware box precision/recall at explicit score and IoU thresholds."""
    ground_truth = {}
    for ann in coco.dataset.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        ground_truth.setdefault((str(ann["image_id"]), int(ann["category_id"])), []).append(
            ann["bbox"]
        )

    predicted = {}
    for result in predictions:
        if result["score"] < score_threshold:
            continue
        predicted.setdefault(
            (str(result["image_id"]), int(result["category_id"])), []
        ).append(result)

    true_positives = false_positives = false_negatives = 0
    for key in ground_truth.keys() | predicted.keys():
        gt_boxes = np.asarray(ground_truth.get(key, []), dtype=np.float64).reshape(-1, 4)
        detections = sorted(predicted.get(key, []), key=lambda item: item["score"], reverse=True)
        matched = set()
        for detection in detections:
            x, y, width, height = detection["bbox"]
            pred_box = np.array([x, y, x + width, y + height], dtype=np.float64)
            if len(gt_boxes) == 0:
                false_positives += 1
                continue
            gt_xyxy = gt_boxes.copy()
            gt_xyxy[:, 2:] += gt_xyxy[:, :2]
            left_top = np.maximum(gt_xyxy[:, :2], pred_box[:2])
            right_bottom = np.minimum(gt_xyxy[:, 2:], pred_box[2:])
            intersection = np.prod(np.maximum(right_bottom - left_top, 0), axis=1)
            pred_area = max(0.0, pred_box[2] - pred_box[0]) * max(
                0.0, pred_box[3] - pred_box[1]
            )
            gt_area = np.maximum(gt_xyxy[:, 2] - gt_xyxy[:, 0], 0) * np.maximum(
                gt_xyxy[:, 3] - gt_xyxy[:, 1], 0
            )
            union = pred_area + gt_area - intersection
            ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            detection_matched = False
            for idx in np.argsort(ious)[::-1]:
                if ious[idx] < iou_threshold:
                    break
                if int(idx) not in matched:
                    matched.add(int(idx))
                    true_positives += 1
                    detection_matched = True
                    break
            if not detection_matched:
                false_positives += 1
        false_negatives += len(gt_boxes) - len(matched)

    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return precision, recall, f1


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    use_bfloat16=False,
    max_dets=100,
    visualization=None,
    visualization_dir=None,
    logger=None,
):
    """Run the detector over val2017 and score it with COCOeval."""
    model.eval()
    results = []
    visualized_count = 0
    visualization = visualization or {}
    for step, (images, targets) in enumerate(loader, start=1):
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.amp.autocast("cuda", enabled=use_bfloat16):
            outputs = model(images)
        if (
            visualization.get("enabled", False)
            and visualization_dir is not None
            and is_main()
        ):
            for image, target, output in zip(images, targets, outputs):
                if visualized_count >= visualization.get("num_images", 40):
                    break
                image_id = int(target["image_id"].item())
                original_id = loader.dataset.original_image_id(image_id)
                image_info = loader.dataset.coco.imgs[original_id]
                filename = os.path.basename(image_info["file_name"])
                save_path = os.path.join(visualization_dir, filename)
                _draw_detection_visualization(
                    image,
                    target,
                    output,
                    loader.dataset,
                    save_path,
                    score_threshold=float(visualization.get("score_threshold", 0.5)),
                    draw_ground_truth=visualization.get("draw_ground_truth", True),
                )
                visualized_count += 1
        if logger is not None and (step == 1 or step % 50 == 0):
            logger.info(
                f"Detection inference: {step}/{len(loader)} images processed; "
                f"{visualized_count} visualizations saved"
            )
        for target, output in zip(targets, outputs):
            image_id = int(target["image_id"].item())
            if hasattr(loader.dataset, "original_image_id"):
                image_id = loader.dataset.original_image_id(image_id)
            boxes = output["boxes"].float().cpu()
            scores = output["scores"].float().cpu()
            labels = output["labels"].cpu()
            keep = scores.argsort(descending=True)[:max_dets]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            rles = encode_masks(output["masks"].float().cpu()[keep])
            xywh = boxes.clone()
            xywh[:, 2:] -= xywh[:, :2]
            for box, score, label, rle in zip(xywh.tolist(), scores.tolist(), labels.tolist(), rles):
                category_id = loader.dataset.category_id_for_label(label)
                if category_id is None:
                    continue
                results.append({
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [round(c, 3) for c in box],
                    "score": float(score),
                    "segmentation": rle,
                })
    model.train()

    gathered = [r for shard in gather_object(results) for r in shard]
    metrics = {"AP_box": 0.0, "AP_mask": 0.0}
    if is_main() and len(gathered) > 0:
        import copy

        from pycocotools.cocoeval import COCOeval

        # COCOeval rewrites the ground-truth polygons in place (annToRLE), so it
        # is given a copy -- the dataset keeps returning usable segmentations.
        coco_gt = copy.deepcopy(loader.dataset.coco)
        coco_dt = coco_gt.loadRes(gathered)
        for iou_type, key in (("bbox", "box"), ("segm", "mask")):
            coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            metrics[f"AP_{key}"] = 100.0 * float(coco_eval.stats[0])
            metrics[f"AP50_{key}"] = 100.0 * float(coco_eval.stats[1])
            metrics[f"AP75_{key}"] = 100.0 * float(coco_eval.stats[2])

            # Small agricultural datasets often have only a handful of behaviour
            # categories.  Report per-class AP so label-efficient gains cannot be
            # hidden by a dominant/easy class.  Avoid flooding standard COCO logs.
            if len(coco_eval.params.catIds) <= 20:
                precision = coco_eval.eval.get("precision", None)
                if precision is not None:
                    for cat_idx, cat_id in enumerate(coco_eval.params.catIds):
                        p_cls = precision[:, :, cat_idx, 0, -1]
                        p_cls = p_cls[p_cls > -1]
                        if p_cls.size == 0:
                            continue
                        cat_name = coco_gt.cats.get(cat_id, {}).get("name", str(cat_id))
                        safe_name = str(cat_name).replace(" ", "_")
                        metrics[f"AP_{key}_class_{safe_name}"] = 100.0 * float(p_cls.mean())
    if is_main():
        metrics["Visualizations_saved"] = visualized_count
        score_threshold = float(visualization.get("score_threshold", 0.5))
        iou_threshold = float(visualization.get("iou_threshold", 0.5))
        precision, recall, f1 = _box_precision_recall(
            loader.dataset.coco, gathered, score_threshold, iou_threshold
        )
        suffix = f"IoU{int(iou_threshold * 100)}_score{int(score_threshold * 100)}"
        metrics[f"Precision_box_{suffix}"] = 100.0 * precision
        metrics[f"Recall_box_{suffix}"] = 100.0 * recall
        metrics[f"F1_box_{suffix}"] = 100.0 * f1
    metrics = gather_object(metrics)[0]
    return metrics


def main(params, args):
    run = setup_experiment(params, args)
    device, rank, world_size = run['device'], run['rank'], run['world_size']
    logger, loggers, ckpt_dir = run['logger'], run['loggers'], run['ckpt_dir']

    data_params, opt_params = params['data'], params['opt']
    det_params = params.get('detection', {})
    num_classes = data_params.get('num_classes', COCO_NUM_CLASSES)
    img_size = det_params.get('img_size', 1024)

    # -- model: pre-trained ViT + FPN + Mask R-CNN heads.
    #    The encoder keeps its pre-training grid; positional embeddings are
    #    interpolated to the detection resolution at every forward.
    encoder = build_pretrained_encoder(params, device)
    model = init_detection_model(
        encoder,
        num_classes=num_classes,
        out_layers=params['model'].get('out_layers', [3, 5, 7, 11]),
        fpn_channels=det_params.get('fpn_channels', 256),
        img_size=img_size,
        window_size=params['model'].get('window_size', 14),
        use_checkpoint=params['model'].get('use_checkpoint', True),
        freeze_backbone=params['model'].get('freeze_backbone', False),
        train_min_sizes=det_params.get('train_min_sizes'),
    ).to(device)

    # -- data
    common = dict(
        dataset_name=data_params['dataset_name'],
        pin_mem=data_params['pin_memory'],
        num_workers=data_params['num_workers'],
        world_size=world_size,
        rank=rank,
        root_path=data_params['root_path'],
        image_folder=data_params.get('image_folder', 'coco'),
        color_jitter_strength=data_params.get('color_jitter_strength', 0.0),
        repeat_factor_threshold=data_params.get('repeat_factor_threshold'),
        collator=collate_detection,
    )
    eval_split = data_params.get('eval_split', 'val2017')
    eval_common = {**common, 'image_dir': data_params.get('eval_image_dir')}
    val_dataset, _, _ = make_dataset(
        batch_size=1,
        training=False,
        drop_last=False,
        split=eval_split,
        **eval_common)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=data_params.get('eval_batch_size_per_replica', 1),
        sampler=ShardSampler(val_dataset, world_size, rank),
        num_workers=data_params['num_workers'], pin_memory=data_params['pin_memory'],
        collate_fn=collate_detection)

    resume_path = params.get('resume', {}).get('resume_path', None)
    if params.get('eval_only', False):
        if resume_path is None:
            raise ValueError("Evaluation-only mode requires `resume.resume_path`.")
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Detection checkpoint not found: {resume_path}")
        logger.info(f"Running evaluation-only mode on {resume_path}")
        model, _, _, _, _, _ = load_downstream_checkpoint(resume_path, model)
        visualization = params.get("visualization", {})
        visualization_dir = os.path.join(run['log_dir'], 'visualizations')
        results = evaluate(
            model,
            val_loader,
            device,
            opt_params.get('use_bfloat16', True),
            max_dets=params['logging']['eval'].get('max_dets', 100),
            visualization=visualization,
            visualization_dir=visualization_dir,
            logger=logger,
        )
        logger.info(
            "Evaluation results: "
            + ", ".join(f"{key}: {value:.2f}" for key, value in results.items())
        )
        if visualization.get("enabled", False):
            logger.info(f"Detection visualizations: {visualization_dir}")
        if is_main():
            import yaml
            with open(os.path.join(run['log_dir'], 'eval_results.yaml'), 'w') as f:
                yaml.safe_dump({'task': 'coco_detection_instance_segmentation',
                                **{k: float(v) for k, v in results.items()}}, f)
        loggers.close()
        teardown()
        return

    train_split = data_params.get('train_split', 'train2017')
    _, train_loader, train_sampler = make_dataset(
        batch_size=data_params['batch_size_per_replica'],
        training=True,
        drop_last=True,
        split=train_split,
        label_fraction=data_params.get('label_fraction', 1.0),
        subset_seed=data_params.get('subset_seed', opt_params.get('global_seed', 0)),
        subset_strategy=data_params.get('subset_strategy', 'random_nested'),
        **common)
    ipe = len(train_loader)
    logger.info(f"#train: {len(train_loader.dataset)} (ipe {ipe}), #val: {len(val_dataset)}")

    # -- optimization: AdamW, 1 epoch linear warmup then cosine
    num_epochs = opt_params['epochs']
    optimizer = get_finetune_optimizer(
        model,
        optimizer_name=opt_params.get('name', 'adamw'),
        base_lr=opt_params['lr']['base_lr'],
        weight_decay=opt_params['weight_decay'],
        bias_decay=opt_params.get('bias_decay', False),
        norm_decay=opt_params.get('norm_decay', False),
        backbone_lr_scale=opt_params['lr'].get('backbone_lr_scale', 1.0),
        backbone_prefixes=('body', 'backbone'),
        world_size=world_size,
        batch_size_per_replica=data_params['batch_size_per_replica'],
        base_lr_batch_size=opt_params['lr'].get('base_lr_batch_size', 16),
        auto_lr_scaling=opt_params['lr'].get('auto_lr_scaling', False),
    )
    lr_scheduler = get_warmup_cosine_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=int(opt_params['lr'].get('warmup_epochs', 1) * ipe),
        start_lr=opt_params['lr'].get('start_lr', 0.0),
        ref_lr=opt_params['lr']['base_lr'],
        T_max=num_epochs * ipe,
        final_lr=opt_params['lr'].get('final_lr', 0.0),
    )
    use_bfloat16 = opt_params.get('use_bfloat16', True)
    scaler = get_gradient_scaler(use_bf16=use_bfloat16, device=device)

    if args.distributed:
        model = DistributedDataParallel(model, device_ids=[rank], output_device=rank,
                                        find_unused_parameters=False)

    start_epoch = 1
    if resume_path is not None:
        assert os.path.isfile(resume_path), f"Resume path {resume_path} not found!"
        model, optimizer, scaler, lr_scheduler, start_epoch, _ = load_downstream_checkpoint(
            resume_path, model, optimizer, scaler, lr_scheduler)
        start_epoch += 1

    eval_freq = params['logging']['eval']['eval_epoch_freq']
    log_freq = params['logging']['log_step_freq']
    best = {'AP_box': -1.0, 'AP_mask': -1.0}
    model.train()
    logger.info(f"Starting COCO fine-tuning for {num_epochs} epochs "
                f"(global batch {data_params['batch_size_per_replica'] * world_size})")

    for epoch in range(start_epoch, num_epochs + 1):
        train_sampler.set_epoch(epoch)
        meters = {}
        for step, (images, targets) in enumerate(train_loader):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", enabled=use_bfloat16):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            optimizer.zero_grad()
            if use_bfloat16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if opt_params.get('clip_grad', 0.0) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), opt_params['clip_grad'])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if opt_params.get('clip_grad', 0.0) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), opt_params['clip_grad'])
                optimizer.step()
            lr_scheduler.step()

            for k, v in list(loss_dict.items()) + [('loss', loss)]:
                meters.setdefault(k, AverageMeter()).step(float(v))
            if step % log_freq == 0:
                logger.info(f"Epoch [{epoch}/{num_epochs}] Step [{step}/{ipe}] "
                            + " ".join(f"{k}: {m.avg:.4f}" for k, m in meters.items())
                            + f" lr: {lr_scheduler.get_current_lr():.2e}")
                loggers.log({f'Loss/{k}': m.avg for k, m in meters.items()}
                            | {'LR/lr': lr_scheduler.get_current_lr()},
                            step=(epoch - 1) * ipe + step)

        if epoch % eval_freq == 0 or epoch == num_epochs:
            visualization = params.get("visualization", {})
            results = evaluate(model, val_loader, device, use_bfloat16,
                               max_dets=params['logging']['eval'].get('max_dets', 100),
                               visualization=visualization,
                               visualization_dir=os.path.join(run['log_dir'], 'visualizations'),
                               logger=logger)
            logger.info(f"[epoch {epoch}] " + ", ".join(f"{k}: {v:.2f}" for k, v in results.items()))
            loggers.log({f'Val/{k}': v for k, v in results.items()}, step=epoch * ipe)
            if results.get('AP_box', -1) > best['AP_box']:
                best = results
                if is_main() and params['logging']['ckpt'].get('save_best', True):
                    save_downstream_checkpoint(
                        os.path.join(ckpt_dir, 'coco_maskrcnn_best.pth'), epoch * ipe, epoch,
                        model, optimizer, scaler, lr_scheduler, best_metric=best['AP_box'])

        if is_main() and params['logging']['ckpt'].get('save_latest', True):
            save_downstream_checkpoint(
                os.path.join(ckpt_dir, 'coco_maskrcnn_latest.pth'), epoch * ipe, epoch,
                model, optimizer, scaler, lr_scheduler, best_metric=best['AP_box'])

    logger.info(f"COCO best AP^box: {best['AP_box']:.2f}, AP^mask: {best['AP_mask']:.2f}")
    if is_main():
        import yaml
        with open(os.path.join(run['log_dir'], 'eval_results.yaml'), 'w') as f:
            yaml.safe_dump({'task': 'coco_detection_instance_segmentation',
                            **{k: float(v) for k, v in best.items()}}, f)
    loggers.close()
    teardown()
