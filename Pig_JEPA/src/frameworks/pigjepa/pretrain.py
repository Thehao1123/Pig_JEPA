import argparse
import os
import yaml
import copy
from typing import List
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from torch.cuda import Event as CUDAEvent

from src.utils.masks import get_mask_collator
from src.models import init_model
from src.utils.distributed import init_distributed_mode, get_rank, get_world_size
from src.utils.distributed import is_main_process as is_main
from src.utils.log import setup_logging, get_logger, AverageMeter
from src.dataset import make_jepa_transforms, make_dataset
from src.utils.opt.optimzer import get_pretrain_optimizer
from src.utils.opt.scheduler import get_cosine_wd_scheduler, get_ema_scheduler, get_warmup_cosine_lr_scheduler, get_lambda_scheduler
from src.utils.opt.scaler import get_gradient_scaler
from src.utils.opt.optimzer import load_checkpoint, save_jepa_checkpoint
from src.eval.feature_extractor import KNNEvaluatorDistributed, build_feature_bank_ddp

from src.frameworks.pigjepa.attention import SelfGuidedAttention

def logical_or_for_mask(tensors: List[torch.Tensor]) -> torch.Tensor:
    """
    params: tensors: List of boolean tensors of the same shape [(B, N), ...]
    returns: torch.Tensor: element-wise logical OR result of shape (B, N)
    """
    if not tensors:
        raise ValueError("Tensor list cannot be empty.")
    stacked = torch.stack(tensors)
    return stacked.amax(dim=0)

def generate_pig_masks(regions: torch.Tensor):
    """Build sequential Pig context/target masks.

    For target R_{i+1}, the context is the cumulative union R_1..R_i.
    Mask convention: context mask 0=visible, 1=masked; target mask 1=loss.
    """
    B, D, N = regions.shape
    if D < 2:
        raise ValueError("Pig requires at least two regions")

    # cumulative[:, i] = R_1 U ... U R_{i+1}.  The old code duplicated
    # R_1 for the second step (off-by-one), so later targets saw too little
    # context.
    cumulative = regions[:, :-1, :].bool().cumsum(dim=1).clamp_max(1).bool()
    # Predictor arithmetic expects numeric 0/1 masks (bool subtraction is not
    # supported by recent PyTorch versions).
    context_masks = (~cumulative).float().reshape(B * (D - 1), N)
    target_masks = regions[:, 1:, :].float().reshape(B * (D - 1), N)
    return context_masks, target_masks


def masked_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Region-balanced Smooth-L1 loss.

    Each mask row contributes equally regardless of its area.  This matters for
    Pig because the residual/background region is usually much larger than each
    foreground region and would otherwise dominate the objective.
    """
    mask = mask.bool()
    per_token = F.smooth_l1_loss(pred, target, reduction='none').mean(dim=-1)
    denom = mask.sum(dim=1).clamp_min(1)
    per_sample = (per_token * mask).sum(dim=1) / denom
    valid = mask.any(dim=1)
    return per_sample[valid].mean() if valid.any() else pred.new_zeros(())


def masked_cosine_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Region-balanced cosine feature loss over selected target patches."""
    mask = mask.bool()
    pred_n = F.normalize(pred, dim=-1)
    target_n = F.normalize(target, dim=-1)
    per_token = 1.0 - (pred_n * target_n).sum(dim=-1)
    denom = mask.sum(dim=1).clamp_min(1)
    per_sample = (per_token * mask).sum(dim=1) / denom
    valid = mask.any(dim=1)
    return per_sample[valid].mean() if valid.any() else pred.new_zeros(())


def _square_side(n: int) -> int:
    side = int(round(n ** 0.5))
    if side * side != n:
        raise ValueError(f"Dense geometric JEPA loss requires a square patch grid, got N={n}")
    return side


def masked_multiscale_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pool_factors=(2, 4),
):
    """Detection-oriented multi-scale latent prediction.

    Target patches are pooled with mask-normalized adaptive pooling.  Therefore a
    coarse cell summarizes only target tokens rather than leaking visible-context
    tokens into the target.  This explicitly trains the predictor at multiple
    spatial supports used by dense detectors/FPNs.
    """
    b, n, d = pred.shape
    side = _square_side(n)
    mask_f = mask.float().view(b, 1, side, side)
    pred_map = pred.transpose(1, 2).reshape(b, d, side, side)
    target_map = target.transpose(1, 2).reshape(b, d, side, side)

    losses = []
    for factor in pool_factors:
        factor = int(factor)
        if factor <= 1:
            continue
        out_side = max(1, int(round(side / factor)))
        pooled_m = F.adaptive_avg_pool2d(mask_f, (out_side, out_side))
        pooled_p = F.adaptive_avg_pool2d(pred_map * mask_f, (out_side, out_side))
        pooled_t = F.adaptive_avg_pool2d(target_map * mask_f, (out_side, out_side))
        pooled_p = pooled_p / pooled_m.clamp_min(1.0e-6)
        pooled_t = pooled_t / pooled_m.clamp_min(1.0e-6)

        # Cells with any target support participate; weight by target occupancy so
        # tiny slivers do not contribute as strongly as well-supported cells.
        valid = pooled_m.squeeze(1) > 1.0e-6
        if not valid.any():
            continue
        p = pooled_p.permute(0, 2, 3, 1)
        t = pooled_t.permute(0, 2, 3, 1)
        regression = F.smooth_l1_loss(p, t, reduction='none').mean(dim=-1)
        angular = 1.0 - (F.normalize(p, dim=-1) * F.normalize(t, dim=-1)).sum(dim=-1)
        occupancy = pooled_m.squeeze(1)
        value = (regression + 0.5 * angular) * occupancy
        denom = (valid.float() * occupancy).sum().clamp_min(1.0)
        losses.append((value * valid).sum() / denom)

    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def masked_local_geometry_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
):
    """Preserve local latent geometry inside target regions.

    Pig behaviours are often distinguished by relative body-part configuration.
    This term does not reconstruct pixels; it makes the predicted target retain
    the teacher's local horizontal/vertical/diagonal affinity topology.
    """
    b, n, d = pred.shape
    side = _square_side(n)
    p = F.normalize(pred, dim=-1).view(b, side, side, d)
    t = F.normalize(target, dim=-1).view(b, side, side, d)
    m = mask.bool().view(b, side, side)

    losses = []
    shifts = ((0, 1), (1, 0), (1, 1), (1, -1))
    for dy, dx in shifts:
        y0a, y1a = (0, side - dy) if dy >= 0 else (-dy, side)
        y0b, y1b = (dy, side) if dy >= 0 else (0, side + dy)
        if dx >= 0:
            x0a, x1a, x0b, x1b = 0, side - dx, dx, side
        else:
            x0a, x1a, x0b, x1b = -dx, side, 0, side + dx
        if y1a <= y0a or x1a <= x0a:
            continue

        pair_mask = m[:, y0a:y1a, x0a:x1a] & m[:, y0b:y1b, x0b:x1b]
        if not pair_mask.any():
            continue
        pred_rel = (
            p[:, y0a:y1a, x0a:x1a] * p[:, y0b:y1b, x0b:x1b]
        ).sum(dim=-1)
        target_rel = (
            t[:, y0a:y1a, x0a:x1a] * t[:, y0b:y1b, x0b:x1b]
        ).sum(dim=-1)
        rel = F.smooth_l1_loss(pred_rel, target_rel, reduction='none')
        losses.append(rel[pair_mask].mean())

    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def masked_context_relation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    context_mask: torch.Tensor,
    target_mask: torch.Tensor,
):
    """Match target-to-context semantic relations in teacher latent space."""
    visible = (~context_mask.bool()).float()
    denom = visible.sum(dim=1, keepdim=True).clamp_min(1.0)
    context_proto = (target * visible.unsqueeze(-1)).sum(dim=1) / denom
    context_proto = F.normalize(context_proto, dim=-1)

    pred_sim = (F.normalize(pred, dim=-1) * context_proto.unsqueeze(1)).sum(dim=-1)
    target_sim = (F.normalize(target, dim=-1) * context_proto.unsqueeze(1)).sum(dim=-1)
    rel = F.smooth_l1_loss(pred_sim, target_sim, reduction='none')
    mask = target_mask.bool()
    denom_t = mask.sum(dim=1).clamp_min(1)
    per_sample = (rel * mask).sum(dim=1) / denom_t
    valid = mask.any(dim=1)
    return per_sample[valid].mean() if valid.any() else pred.new_zeros(())


def predictive_objective(
    pred: torch.Tensor,
    target: torch.Tensor,
    context_mask: torch.Tensor,
    target_mask: torch.Tensor,
    framework_cfg: dict,
    progress: float,
):
    """Composite Pig-JEPA objective with independently ablatable terms."""
    base = masked_smooth_l1_loss(pred, target, target_mask)
    cosine = masked_cosine_loss(pred, target, target_mask)

    dense_cfg = framework_cfg.get('dense_geometry', {})
    cosine_w = float(framework_cfg.get('cosine_loss_weight', 0.0))
    ms_w = float(dense_cfg.get('multiscale_weight', 0.0))
    geom_w = float(dense_cfg.get('local_geometry_weight', 0.0))
    relation_w = float(dense_cfg.get('context_relation_weight', 0.0))
    pool_factors = tuple(dense_cfg.get('pool_factors', [2, 4]))
    warmup_ratio = float(dense_cfg.get('warmup_ratio', 0.10))
    if warmup_ratio <= 0:
        ramp = 1.0
    else:
        ramp = min(1.0, max(0.0, float(progress) / warmup_ratio))

    multiscale = pred.new_zeros(())
    geometry = pred.new_zeros(())
    context_relation = pred.new_zeros(())
    if ms_w > 0:
        multiscale = masked_multiscale_loss(pred, target, target_mask, pool_factors)
    if geom_w > 0:
        geometry = masked_local_geometry_loss(pred, target, target_mask)
    if relation_w > 0:
        context_relation = masked_context_relation_loss(
            pred, target, context_mask, target_mask
        )

    total = (
        base
        + cosine_w * cosine
        + ramp * (
            ms_w * multiscale
            + geom_w * geometry
            + relation_w * context_relation
        )
    )
    parts = {
        'base': base.detach(),
        'cosine': cosine.detach(),
        'multiscale': multiscale.detach(),
        'geometry': geometry.detach(),
        'context_relation': context_relation.detach(),
        'aux_ramp': float(ramp),
    }
    return total, parts


def unwrap_model(model):
    """Return the underlying module for both DDP and single-GPU execution."""
    return model.module if hasattr(model, 'module') else model

def indices_to_binary_mask(masks, N, device=None):
    """
    masks: list of length Nd.
           each m is LongTensor of shape (B, Mp) containing token indices to mask, Mp is a number of masked patches
    N: total token length
    """
    B = masks[0].shape[0]
    binary_masks = []
    for m in masks:
        binary_mask = torch.zeros((B, N), device=device)
        binary_mask.scatter_(1, m, 1)
        binary_masks.append(binary_mask)
    return torch.stack(binary_masks, dim=0)  # (Nd, B, N)

def calculate_masked_ratio(masks: torch.Tensor) -> float:
    """Calculate the average masked ratio from binary masks.
    params: masks: (B*block_num, N) binary masks, 1 for masked, 0 for keep
    returns: float: average masked ratio
    """
    total_elements = masks.numel()
    masked_elements = masks.sum().item()
    return masked_elements / total_elements
    
def main(params, args):
    """Pre-training function for Pig-JEPA.
    We use following words in the code:
    - encoder: the main JEPA model that encodes the context patch
    - predictor: the prediction head that predicts the target patch representation from the context representation
    - target_encoder: the momentum encoder that encodes the target patch
    - Mp: Number of masked patches, which is shared accross samples in a batch
    - Nenc: Number of context blocks
    - Npred: Number of target blocks
    - Nd: Number of descriminative regions
    - (C, H, W): Channel, Height, Width of the input image
    - (d, h, w): Dimension, Height, Width of the feature map
    - for masking, we assume 0 to be 'keep' and 1 to be 'masked', i.e., each discriminative region has 0s in its area and 1s elsewhere.
    """
    # -- init distributed mode
    init_distributed_mode(args)
    
    rank = get_rank()
    world_size = get_world_size()
    device = torch.device(f'cuda:%s'%args.gpu)
    
    # -- setup logging
    setup_logging(rank, world_size)
    logger = get_logger()
    logger.info(f"Using device: {device}, rank: {rank}, world_size: {world_size}")
    
    # -- make logging stuff
    if is_main():
        log_dir = params['logging']['log_dir']
        use_wandb = params['logging']['wandb'].get('use_wandb', False)
        use_tensorboard = params['logging'].get('use_tensorboard', False)
        use_csv = params['logging'].get('use_csv', False)
        tb_logdir = os.path.join(log_dir, 'tb_logs')
        ckpt_logdir = os.path.join(log_dir, 'checkpoints')
        vis_logdir = os.path.join(log_dir, 'visualizations')
        # this experiment
        os.makedirs(log_dir, exist_ok=True)
        # directory for tensorboard logs
        os.makedirs(tb_logdir, exist_ok=True)
        # directory for saving models
        os.makedirs(ckpt_logdir, exist_ok=True)
        # directory for visualizations
        os.makedirs(vis_logdir, exist_ok=True)
        if use_wandb:
            from src.utils.log import WandbLogger
            wandb_logger = WandbLogger(
                project_name=params['logging']['wandb']['project_name'],
                run_name=params['logging']['wandb']['run_name'],
                entity=params['logging']['wandb']['entity'],
                config=params,
                rank=rank
            )
        if use_tensorboard:
            from src.utils.log import TensorboardLogger
            tensorboard_logger = TensorboardLogger(
                log_dir=tb_logdir,
                rank=rank
            )
        if use_csv:
            from src.utils.log import CSVLogger
            csv_logger = CSVLogger(
                log_dir=log_dir,
                rank=rank
            )
        
        # save config file
        config_save_path = os.path.join(log_dir, 'config.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(params, f)    
    else:
        use_csv = False
        use_tensorboard = False
        use_wandb = False
    
    # -- init model
    logger.info("Initializing model...")
    framework_name = params['framework']['name']
    model_name = params['framework']['model']['name']
    model_id = f"{framework_name}_{model_name}"
    patch_size = params['mask']['patch_size']
    crop_size = params['data']['augmentation']['crop_size']
    encoder, predictor = init_model(device, patch_size=patch_size, **params['framework']['model'], crop_size=crop_size, use_masked_vit=True)
    logger.info(f"Model Info: Encoder: {encoder} \n Predictor: {predictor}")
    target_encoder = copy.deepcopy(encoder)
    
    # -- make data & transforms
    logger.info("Initializing data...")
    mask_collator = get_mask_collator(**params['mask'], input_size=crop_size)
    mask_info = mask_collator.get_info()
    logger.info(f"Mask Info: {mask_info}")
    
    train_transform, test_transform = make_jepa_transforms(
        crop_size=crop_size,
        crop_scale=params['data']['augmentation']['crop_scale'],
        color_jitter=params['data']['augmentation']['color_jitter_strength'],
        horizontal_flip=params['data']['augmentation']['use_horizontal_flip'],
        color_distortion=params['data']['augmentation']['use_color_distortion'],
        gaussian_blur=params['data']['augmentation']['use_gaussian_blur'],
    )

    _, train_loader, train_sampler = make_dataset(
        dataset_name=params['data']['dataset_name'],
        transform=train_transform,
        batch_size=params['data']['batch_size_per_replica'],
        collator=mask_collator,
        pin_mem=params['data']['pin_memory'],
        num_workers=params['data']['num_workers'],
        world_size=world_size,
        rank=rank,
        root_path=params['data']['root_path'],
        image_folder=params['data'].get('image_folder', None),
        data=params['data']['dataset_name'],
    )
    eval_strategy = params['logging']['eval'].get('eval_strategy', 'none')
    train_subset_loader = val_loader = None
    if eval_strategy == 'knn':
        _, train_subset_loader, _ = make_dataset(
            dataset_name=params['data']['dataset_name'],
            transform=test_transform,
            batch_size=params['data']['batch_size_per_replica'],
            collator=mask_collator,
            pin_mem=params['data']['pin_memory'],
            num_workers=params['data']['num_workers'],
            world_size=world_size, rank=rank, root_path=params['data']['root_path'],
            training=True, subset_file=params['data'].get('train_subset_file', None),
            image_folder=params['data'].get('image_folder', None),
            data=params['data']['dataset_name'],
        )
        _, val_loader, _ = make_dataset(
            dataset_name=params['data']['dataset_name'], transform=test_transform,
            batch_size=params['data']['batch_size_per_replica'], collator=None,
            pin_mem=params['data']['pin_memory'], num_workers=params['data']['num_workers'],
            world_size=world_size, rank=rank, root_path=params['data']['root_path'],
            training=False, image_folder=params['data'].get('image_folder', None),
            data=params['data']['dataset_name'],
        )
    ipe = len(train_loader)
    logger.info(f"Data Info: Dataset: {params['data']['dataset_name']}, #Images: {len(train_loader.dataset)}, IPE: {ipe}")
    
    # -- init optimizer and scheduler
    opt_params = params['opt']
    num_epochs = opt_params['epochs']
    optimizer = get_pretrain_optimizer(
        encoder=encoder,
        predictor=predictor,
        optimizer_name=opt_params['name'],
        bias_decay=opt_params['bias_decay'],
        norm_decay=opt_params['norm_decay'],
    )
    lr_scheduler = get_warmup_cosine_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=ipe*opt_params['lr_warmup_epochs'],
        start_lr=opt_params['lr_start'],
        ref_lr=opt_params['lr_warmup'],
        T_max=ipe*num_epochs,
        final_lr=opt_params['lr_end'],
        fix_lr_thres=opt_params['fix_lr_thres'],
        fix_strategy=opt_params['fix_lr_strategy'],
    )
    wd_scheduler = get_cosine_wd_scheduler(
        optimizer=optimizer,
        ref_wd=opt_params['wd_start'],
        T_max=ipe*num_epochs,
        final_wd=opt_params['wd_end'],
        fix_wd_thres=opt_params['fix_wd_thres'],
        fix_strategy=opt_params['fix_wd_strategy'],
    )
    ema_scheduler = get_ema_scheduler(
        ema_start=params['framework']['model']['ema_start'],
        ema_end=params['framework']['model']['ema_end'],
        num_epochs=num_epochs,
        iters_per_epoch=ipe,
        ipe_scale=opt_params['ipe_scale']
    )
    lambda_scheduler = get_lambda_scheduler(
        lambda_start=params['framework']['lambda']['lambda_start'],
        lambda_end=params['framework']['lambda']['lambda_end'],
        num_epochs=num_epochs,
        iters_per_epoch=ipe,
        ipe_scale=opt_params['ipe_scale']
    )
    scaler = get_gradient_scaler(
        use_bf16=opt_params['use_bfloat16'],
        device=device
    )
    
    # -- build attention module
    attn_config = params['framework']['attention']
    attn = SelfGuidedAttention(**attn_config)
    region_depths = list(dict.fromkeys(attn_config.get('feature_depths', [attn.depth])))
    region_depth_weights = attn_config.get('feature_depth_weights', None)
    if region_depth_weights is None:
        region_depth_weights = [1.0] * len(region_depths)
    if len(region_depth_weights) != len(region_depths):
        raise ValueError(
            "attention.feature_depth_weights must match attention.feature_depths"
        )
    region_depth_weights = [float(w) for w in region_depth_weights]
    weight_sum = sum(region_depth_weights)
    if weight_sum <= 0:
        raise ValueError("attention.feature_depth_weights must sum to > 0")
    region_depth_weights = [w / weight_sum for w in region_depth_weights]
    logger.info(
        f"Pig-JEPA region features: depths={region_depths}, weights={region_depth_weights}"
    )
    
    if args.distributed:
        encoder = DistributedDataParallel(encoder, static_graph=True)
        predictor = DistributedDataParallel(predictor, static_graph=True)
        target_encoder = DistributedDataParallel(target_encoder, static_graph=True)
    
    # -- freeze target encoder params
    for param in target_encoder.parameters():
        param.requires_grad = False
    logger.info("Target encoder parameters frozen.")

    start_epoch = 1
    # -- resume training if needed
    resume_path = params['resume']['resume_path']
    if resume_path is not None:
        assert os.path.isfile(resume_path), f"Resume path {resume_path} not found!, Please check the path."
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            resume_path, encoder, predictor, target_encoder, optimizer, scaler, lr_scheduler, wd_scheduler, ema_scheduler
        )
        logger.info(f"Resumed from checkpoint: {resume_path} at epoch {start_epoch}")
        logger.info(f"All schedulers and optimizer states are loaded.")
        
    # -- evaluation setup
    eval_strategy = params['logging']['eval'].get('eval_strategy', 'none')
    eval_freq = params['logging']['eval'].get('eval_epoch_freq', num_epochs + 1)
    logger.info(f"Evaluating with strategy: {eval_strategy} every {eval_freq} epochs.")
    if eval_strategy == 'knn':
        knn = KNNEvaluatorDistributed(
            k=params['logging']['eval']['knn_k'],
            temperature=params['logging']['eval']['knn_t'],
            num_classes=params['logging']['eval']['num_classes'],
            feature_dim=unwrap_model(encoder).embed_dim,
            feature_strategies=params['logging']['eval']['feature_strategy'],
        )
    elif eval_strategy not in {'none', None}:
        raise NotImplementedError(f"Evaluation strategy {eval_strategy} not implemented.")
    
    logger.info("Starting training... for %d epochs", num_epochs)
    
    # -- initial update for schedulers
    wd_scheduler.step()
    lr_scheduler.step()
    ema_scheduler.step()
    lambda_scheduler.step()
    
    for epoch in range(start_epoch, num_epochs + 1):
        logger.info(f"Starting epoch {epoch}/{num_epochs}")
        
        # -- set epoch for sampler
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        loss_meter = AverageMeter()
        pig_usage_meter = AverageMeter()
        mask_enc_meter = AverageMeter()
        mask_pred_meter = AverageMeter()
        time_enc_meter = AverageMeter()
        time_pred_meter = AverageMeter()
        component_meters = {
            'base': AverageMeter(),
            'cosine': AverageMeter(),
            'multiscale': AverageMeter(),
            'geometry': AverageMeter(),
            'context_relation': AverageMeter(),
        }
        difficulty_meter = AverageMeter()
        
        for step, (batch, masks_enc, masks_pred) in enumerate(train_loader):
            
            # -- load images and masks
            imgs = batch[0].to(device, non_blocking=True)  # (B, C, H, W)
            labels = batch[1].to(device, non_blocking=True)  # (B,)
            masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]  # [(B, Mp) x Nenc]
            masks_pred = [m.to(device, non_blocking=True) for m in masks_pred] # [(B, Mp) x Npred]
            N = imgs.shape[2] // patch_size * imgs.shape[3] // patch_size  # total number of patches

            context_masks = 1 - (
                indices_to_binary_mask(masks_enc, N, device=imgs.device)
                .permute(1, 0, 2)
                .reshape(-1, N)
            )  # (B*(Nenc), N), 0 for keep, 1 for masked

            target_masks = (
                indices_to_binary_mask(masks_pred, N, device=imgs.device)
                .permute(1, 0, 2)
                .reshape(-1, N)
            )  # (B*(Npred), N), 1 for loss computation, 0 for ignore
            
            # -- forward pass
            with torch.amp.autocast("cuda", enabled=opt_params['use_bfloat16']):
                
                start, end = CUDAEvent(enable_timing=True), CUDAEvent(enable_timing=True)
                start.record()
                global_iter = (epoch - 1) * ipe + step
                total_iters = max(1, num_epochs * ipe - 1)
                training_progress = min(1.0, global_iter / total_iters)
                with torch.no_grad():
                    # Multi-depth EMA features make region discovery less dependent on
                    # a single semantic level: shallow/mid layers retain geometry,
                    # while deep layers contribute behaviour/identity semantics.
                    target_z, region_features = unwrap_model(target_encoder).forward_with_intermediate(
                        imgs, blocks=region_depths
                    )
                    target_z = F.layer_norm(target_z, (target_z.size(-1),))
                    fused_region_z = None
                    for w, feat in zip(region_depth_weights, region_features):
                        feat = F.layer_norm(feat, (feat.size(-1),))
                        feat = F.normalize(feat, dim=-1)
                        fused_region_z = w * feat if fused_region_z is None else fused_region_z + w * feat
                    fused_region_z = F.normalize(fused_region_z, dim=-1)
                end.record()
                torch.cuda.synchronize()
                time_pred_meter.step(start.elapsed_time(end)/1000.0)  # seconds
                
                # sample lambda from bernoulli distribution
                lambda_val = lambda_scheduler.current_lambda()
                random_floor = params['framework'].get('random_jepa_floor', 0.0)
                pig_prob = min(lambda_val, 1.0 - random_floor)
                use_pigjepa = (torch.rand(1).item() < pig_prob)
                
                # -- jepa forward
                def jepa_loss(target_z, context_masks, target_masks, imgs):
                    start.record()
                    context_z = encoder(imgs, masks=context_masks)
                    context_z = context_z.repeat_interleave(len(masks_pred), dim=0)
                    context_masks_rep = context_masks.repeat_interleave(len(masks_pred), dim=0)
                    target_z_pred = predictor(context_z, context_masks_rep, target_masks)
                    target_z_rep = target_z.repeat_interleave(len(masks_pred), dim=0)
                    loss, parts = predictive_objective(
                        target_z_pred,
                        target_z_rep,
                        context_masks_rep,
                        target_masks,
                        params['framework'],
                        training_progress,
                    )

                    end.record()
                    torch.cuda.synchronize()
                    time_enc_meter.step(start.elapsed_time(end)/1000.0)
                    mask_enc_meter.step(calculate_masked_ratio(context_masks_rep))
                    mask_pred_meter.step(calculate_masked_ratio(target_masks))
                    return loss, parts, None

                # -- Pig-JEPA loss
                def pigjepa_loss(target_z, region_z, imgs):
                    # Semantic-structural coherent regions are mined from a hierarchy
                    # of EMA features, then reordered by the adaptive difficulty frontier.
                    region_query = region_z.mean(dim=1, keepdim=True)
                    regions, region_info = attn(
                        region_z,
                        region_query,
                        progress=training_progress,
                        return_info=True,
                    )
                    context_masks_pig, target_masks_pig = generate_pig_masks(regions)
                    context_masks_pig = context_masks_pig.to(imgs.device)
                    target_masks_pig = target_masks_pig.to(imgs.device)

                    start.record()
                    imgs_rep = imgs.repeat_interleave(attn.region_num - 1, dim=0)
                    context_z = encoder(imgs_rep, masks=context_masks_pig)
                    target_z_pred = predictor(
                        context_z, context_masks_pig, target_masks_pig
                    )
                    target_z_rep = target_z.repeat_interleave(attn.region_num - 1, dim=0)
                    loss, parts = predictive_objective(
                        target_z_pred,
                        target_z_rep,
                        context_masks_pig,
                        target_masks_pig,
                        params['framework'],
                        training_progress,
                    )

                    end.record()
                    torch.cuda.synchronize()
                    time_enc_meter.step(start.elapsed_time(end)/1000.0)
                    mask_enc_meter.step(calculate_masked_ratio(context_masks_pig))
                    mask_pred_meter.step(calculate_masked_ratio(target_masks_pig))
                    return loss, parts, region_info

                if use_pigjepa:
                    loss, loss_parts, region_info = pigjepa_loss(target_z, fused_region_z, imgs)
                else:
                    loss, loss_parts, region_info = jepa_loss(target_z, context_masks, target_masks, imgs)

                for key, meter in component_meters.items():
                    meter.step(float(loss_parts[key].item()))
                if region_info is not None:
                    difficulty_meter.step(float(region_info['target_difficulty'].mean().item()))
                pig_usage_meter.step(float(use_pigjepa))
                
            # -- backward pass
            if opt_params['use_bfloat16']:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if opt_params['clip_grad'] > 0.0:
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), opt_params['clip_grad'])
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if opt_params['clip_grad'] > 0.0:
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), opt_params['clip_grad'])
                optimizer.step()
            optimizer.zero_grad()

            # -- update target encoder
            m = ema_scheduler.current_ema()
            with torch.no_grad():
                for param_q, param_k in zip(unwrap_model(encoder).parameters(), unwrap_model(target_encoder).parameters()):
                    param_k.data.mul_(m).add_((1.-m) * param_q.detach().data)
            
            # -- update meters
            loss = loss.item()
            loss_meter.step(loss)

            # -- log info
            log_step = epoch * ipe + step
            if step % params['logging']['log_step_freq'] == 0:
                logger.info(f"Epoch [{epoch}/{num_epochs}] Step [{step}/{ipe}] Loss: {loss_meter.val:.4f} ({loss_meter.avg:.4f}) "
                            f"Mask_enc: {mask_enc_meter.avg} Mask_pred: {mask_pred_meter.avg} "
                            f"Time_enc: {time_enc_meter.avg:.4f}s ({time_enc_meter.avg:.4f}s) "
                            f"Time_pred: {time_pred_meter.avg:.4f}s ({time_pred_meter.avg:.4f}s)"
                            f"Lambda: {lambda_scheduler.current_lambda():.4f} "
                            f"LR: {lr_scheduler.get_current_lr():.6f} WD: {wd_scheduler.get_current_wd():.6f} EMA: {ema_scheduler.current_ema():.4f} "
                            f"Pig-JEPA Usage: {pig_usage_meter.avg:.4f} "
                            f"Progress: {training_progress:.3f} Difficulty: {difficulty_meter.avg:.3f} "
                            f"L_base: {component_meters['base'].avg:.4f} "
                            f"L_ms: {component_meters['multiscale'].avg:.4f} "
                            f"L_geo: {component_meters['geometry'].avg:.4f} "
                            f"L_rel: {component_meters['context_relation'].avg:.4f}"
                            )
                
                # csv log
                if use_csv:
                    log_dict = {
                        'epoch': epoch,
                        'step': log_step,
                        'loss': loss_meter.val,
                        'loss_avg': loss_meter.avg,
                        'mask_enc': mask_enc_meter.avg,
                        'mask_pred': mask_pred_meter.avg,
                        'time_enc': time_enc_meter.avg,
                        'time_enc_avg': time_enc_meter.avg,
                        'time_pred': time_pred_meter.avg,
                        'time_pred_avg': time_pred_meter.avg,
                        'lr': lr_scheduler.get_current_lr(),
                        'wd': wd_scheduler.get_current_wd(),
                        'ema_m': ema_scheduler.current_ema(),
                        'loss_base': component_meters['base'].avg,
                        'loss_cosine': component_meters['cosine'].avg,
                        'loss_multiscale': component_meters['multiscale'].avg,
                        'loss_geometry': component_meters['geometry'].avg,
                        'loss_context_relation': component_meters['context_relation'].avg,
                        'curriculum_difficulty': difficulty_meter.avg,
                        'training_progress': training_progress,
                    }
                    csv_logger.log_metrics(log_dict, step=log_step)
                
                # tensorboard log
                if use_tensorboard:
                    tb_log_dict = {
                        'Loss/step': loss_meter.val,
                        'Loss/avg': loss_meter.avg,
                        'Mask/mask_enc': mask_enc_meter.avg,
                        'Mask/mask_pred': mask_pred_meter.avg,
                        'Time/time_enc_step': time_enc_meter.avg,
                        'Time/time_enc_avg': time_enc_meter.avg,
                        'Time/time_pred_step': time_pred_meter.avg,
                        'Time/time_pred_avg': time_pred_meter.avg,
                        'LR/lr': lr_scheduler.get_current_lr(),
                        'WD/wd': wd_scheduler.get_current_wd(),
                        'EMA/momentum': ema_scheduler.current_ema(),
                        'Loss/base': component_meters['base'].avg,
                        'Loss/cosine': component_meters['cosine'].avg,
                        'Loss/multiscale': component_meters['multiscale'].avg,
                        'Loss/geometry': component_meters['geometry'].avg,
                        'Loss/context_relation': component_meters['context_relation'].avg,
                        'Curriculum/difficulty': difficulty_meter.avg,
                        'Curriculum/progress': training_progress,
                    }
                    tensorboard_logger.log_metrics(tb_log_dict, step=log_step)
                
                # wandb log
                if use_wandb:
                    wandb_log_dict = {
                        'Loss/step': loss_meter.val,
                        'Loss/avg': loss_meter.avg,
                        'Mask/mask_enc': mask_enc_meter.avg,
                        'Mask/mask_pred': mask_pred_meter.avg,
                        'Time/time_enc_step': time_enc_meter.avg,
                        'Time/time_enc_avg': time_enc_meter.avg,
                        'Time/time_pred_step': time_pred_meter.avg,
                        'Time/time_pred_avg': time_pred_meter.avg,
                        'LR/lr': lr_scheduler.get_current_lr(),
                        'WD/wd': wd_scheduler.get_current_wd(),
                        'EMA/momentum': ema_scheduler.current_ema(),
                        'Loss/base': component_meters['base'].avg,
                        'Loss/cosine': component_meters['cosine'].avg,
                        'Loss/multiscale': component_meters['multiscale'].avg,
                        'Loss/geometry': component_meters['geometry'].avg,
                        'Loss/context_relation': component_meters['context_relation'].avg,
                        'Curriculum/difficulty': difficulty_meter.avg,
                        'Curriculum/progress': training_progress,
                    }
                    wandb_logger.log_metrics(wandb_log_dict, step=log_step)

            # -- step schedulers
            lr_scheduler.step()
            wd_scheduler.step()
            ema_scheduler.step()
            lambda_scheduler.step()
            
        # -- evaluate
        if epoch % eval_freq == 0:
            if eval_strategy == 'knn':
                bank_feats, bank_labels = build_feature_bank_ddp(
                    unwrap_model(target_encoder),
                    loader=train_subset_loader,
                    normalize=True,
                    use_amp=opt_params['use_bfloat16'],
                    feature_strategies=knn.feature_strategies,
                )
                for strategy in bank_feats.keys():
                    knn.set_bank(bank_feats[strategy], bank_labels[strategy], strategy)
                results_dict = knn.evaluate_ddp(
                    model=unwrap_model(target_encoder),
                    loader=val_loader,
                    normalize=True,
                    sim_chunk_size=params['logging']['eval'].get('sim_chunk_size', 4096),
                    use_amp=opt_params['use_bfloat16'],
                )
                for strategy in bank_feats.keys():
                    logger.info(f"Epoch [{epoch}/{num_epochs}] KNN Eval Strategy: {strategy} Top-1 Acc: {results_dict[strategy]['top1']:.2f}%, Top-5 Acc: {results_dict[strategy]['top5']:.2f}%")
                    
                    # tensorboard log
                    if use_tensorboard:
                        tb_eval_log_dict = {
                            f'KNN/{strategy}_Top1': results_dict[strategy]['top1'],
                            f'KNN/{strategy}_Top5': results_dict[strategy]['top5'],
                        }
                        tensorboard_logger.log_metrics(tb_eval_log_dict, step=log_step)
                    
                    # wandb log
                    if use_wandb:
                        wandb_eval_log_dict = {
                            f'KNN/{strategy}_Top1': results_dict[strategy]['top1'],
                            f'KNN/{strategy}_Top5': results_dict[strategy]['top5'],
                        }
                        wandb_logger.log_metrics(wandb_eval_log_dict, step=log_step)
            elif eval_strategy not in {'none', None}:
                raise NotImplementedError(f"Evaluation strategy {eval_strategy} not implemented.")

        # -- save checkpoint
        if epoch % params['logging']['ckpt']['ckpt_epoch_freq'] == 0 and is_main():
            save_jepa_checkpoint(
                save_path=os.path.join(ckpt_logdir, f'{model_id}_epoch{epoch}.pth'),
                epoch=epoch,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                opt=optimizer,
                scaler=scaler,
                lr_scheduler=lr_scheduler,
                wd_scheduler=wd_scheduler,
                ema_scheduler=ema_scheduler,
            )
        if params['logging']['ckpt']['save_latest'] and is_main():
            save_jepa_checkpoint(
                save_path=os.path.join(ckpt_logdir, f'{model_id}_latest.pth'),
                epoch=epoch,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                opt=optimizer,
                scaler=scaler,
                lr_scheduler=lr_scheduler,
                wd_scheduler=wd_scheduler,
                ema_scheduler=ema_scheduler,
            )
    
    # -- close loggers
    if is_main():
        if use_wandb:
            wandb_logger.close()
        if use_tensorboard:
            tensorboard_logger.close()
        if use_csv:
            csv_logger.close()

    # -- close distributed process
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    # -- end of main
    logger.info("Training completed. Training results are saved in %s", log_dir)