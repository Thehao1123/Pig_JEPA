"""MS-COCO 2017 detection / instance segmentation loader.

Targets follow the torchvision detection convention (`boxes`, `labels`,
`masks`, `image_id`, `area`, `iscrowd`). Category IDs are remapped to
contiguous foreground labels (1..K); label 0 is reserved for background and
predictions are mapped back to the original COCO IDs for evaluation.
Resizing / normalization / padding is performed by the detector's own
`GeneralizedRCNNTransform`, so the dataset only applies photometric-free
geometric augmentation (random horizontal flip).

Expected layout under `data.root_path`:

    <root>/coco/{train2017,val2017}/*.jpg
    <root>/coco/annotations/instances_{train2017,val2017}.json
"""

import os
import random
from logging import getLogger

import torch
import torchvision
from torchvision.transforms import ColorJitter
import torchvision.transforms.functional as TF
from torch.utils.data import Sampler

logger = getLogger()

COCO_NUM_CLASSES = 91  # 80 things + background, keeping the original id range


def collate_detection(batch):
    return tuple(zip(*batch))


def build_category_label_maps(category_ids):
    """Map arbitrary COCO category IDs to torchvision labels 1..K."""
    sorted_ids = sorted({int(category_id) for category_id in category_ids})
    category_to_label = {
        category_id: index + 1 for index, category_id in enumerate(sorted_ids)
    }
    label_to_category = {label: category_id
                         for category_id, label in category_to_label.items()}
    return category_to_label, label_to_category


def _convert_coco_segm_to_mask(segmentations, height, width):
    """Decode COCO segmentations (polygons, or RLE for crowd regions) to masks."""
    from pycocotools import mask as coco_mask

    masks = []
    for seg in segmentations:
        if isinstance(seg, list):                       # polygons
            rle = coco_mask.merge(coco_mask.frPyObjects(seg, height, width))
        elif isinstance(seg["counts"], list):           # uncompressed RLE
            rle = coco_mask.frPyObjects(seg, height, width)
        else:                                           # compressed RLE
            rle = seg
        mask = coco_mask.decode(rle)
        if mask.ndim > 2:
            mask = mask.any(axis=2)
        masks.append(torch.as_tensor(mask, dtype=torch.uint8))
    if masks:
        return torch.stack(masks, dim=0)
    return torch.zeros((0, height, width), dtype=torch.uint8)


class CocoDetectionDataset(torchvision.datasets.CocoDetection):
    """CocoDetection returning torchvision-style detection targets.

    This subclass normalizes image/annotation id types to strings and builds
    internal mappings so that id type inconsistencies in pycocotools do not
    cause KeyError in multi-worker DataLoader environments.
    """

    def __init__(self, img_folder, ann_file, train=True, hflip_prob=0.5,
                 color_jitter_strength=0.0):
        super().__init__(img_folder, ann_file)
        self.train = train
        self.hflip_prob = hflip_prob if train else 0.0
        strength = float(color_jitter_strength) if train else 0.0
        self.color_jitter = ColorJitter(
            brightness=strength,
            contrast=strength,
            saturation=strength,
            hue=min(0.5, strength / 2),
        ) if strength > 0 else None

        # build string-keyed image and annotation maps from the raw COCO dict
        self._img_map = {str(img['id']): img for img in self.coco.dataset.get('images', [])}
        self.category_to_label, self.label_to_category = build_category_label_maps(
            self.coco.cats.keys()
        )
        self._ann_map = {}
        for ann in self.coco.dataset.get('annotations', []):
            self._ann_map.setdefault(str(ann['image_id']), []).append(ann)

        # normalize self.ids to strings for consistent indexing
        self.ids = [str(i) for i in list(self._img_map.keys())]

        # map original string ids to compact integer ids (1..N) for targets
        # (keeps a stable numeric id for tensors and downstream code)
        self._img_id_to_int = {sid: idx + 1 for idx, sid in enumerate(self.ids)}
        self._int_id_to_img_id = {iid: sid for sid, iid in self._img_id_to_int.items()}

        # -- drop images without any usable annotation from the training set
        if train:
            self.ids = [i for i in self.ids if self._has_valid_annotation(i)]

    def _has_valid_annotation(self, img_id):
        anns = self._ann_map.get(str(img_id), [])
        return any(ann.get("iscrowd", 0) == 0 and ann["bbox"][2] > 1 and ann["bbox"][3] > 1
                   for ann in anns)

    def original_image_id(self, image_id):
        """Map compact tensor image ids back to the original COCO image ids."""
        return self._int_id_to_img_id.get(int(image_id), int(image_id))

    def category_id_for_label(self, label):
        """Map a torchvision foreground label back to its COCO category ID."""
        return self.label_to_category.get(int(label))

    def __getitem__(self, index):
        # load image and annotations using our string-keyed maps to avoid
        # pycocotools id-type mismatches in worker processes
        img_id = self.ids[index]
        img_info = self._img_map.get(str(img_id))
        if img_info is None:
            raise KeyError(str(img_id))
        from PIL import Image

        img_path = os.path.join(self.root, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        w, h = img.size
        if self.color_jitter is not None:
            img = self.color_jitter(img)

        anns = [a for a in self._ann_map.get(str(img_id), []) if a.get("iscrowd", 0) == 0]
        boxes = torch.as_tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]                      # xywh -> xyxy
        boxes[:, 0::2] = boxes[:, 0::2].clamp(min=0, max=w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(min=0, max=h)
        labels = torch.as_tensor(
            [self.category_to_label[int(a["category_id"])] for a in anns],
            dtype=torch.int64,
        )
        masks = _convert_coco_segm_to_mask([a["segmentation"] for a in anns], h, w)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes, labels, masks = boxes[keep], labels[keep], masks[keep]

        img = TF.to_tensor(img)
        if self.hflip_prob > 0 and random.random() < self.hflip_prob:
            img = img.flip(-1)
            masks = masks.flip(-1)
            boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + \
                torch.tensor([w, 0, w, 0])

        # use compact integer id for `image_id` tensor
        image_id = self._img_id_to_int.get(str(img_id), index)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": torch.as_tensor([a["area"] for a in anns], dtype=torch.float32)[keep],
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return img, target



def _class_balanced_nested_order(dataset, seed=0):
    """Build a deterministic nested image order with early class coverage.

    The order is fixed once for a seed; taking any prefix therefore yields nested
    1/5/10/...% subsets.  At each step we draw from the category with the lowest
    fraction of its available images already represented.  This reduces the
    chance that rare pig behaviours disappear entirely at tiny label budgets.
    """
    rng = random.Random(int(seed))
    ids = list(dataset.ids)
    fallback = ids.copy()
    rng.shuffle(fallback)

    img_cats = {}
    all_cats = set()
    for img_id in ids:
        cats = {
            int(a["category_id"])
            for a in dataset._ann_map.get(str(img_id), [])
            if a.get("iscrowd", 0) == 0 and a["bbox"][2] > 1 and a["bbox"][3] > 1
        }
        img_cats[img_id] = cats
        all_cats.update(cats)

    if not all_cats:
        return fallback

    cats = sorted(all_cats)
    tie_order = cats.copy()
    rng.shuffle(tie_order)
    tie_rank = {c: i for i, c in enumerate(tie_order)}

    cat_to_ids = {c: [i for i in ids if c in img_cats[i]] for c in cats}
    for c in cats:
        rng.shuffle(cat_to_ids[c])
    totals = {c: len(cat_to_ids[c]) for c in cats}
    selected_counts = {c: 0 for c in cats}
    ptr = {c: 0 for c in cats}

    selected = set()
    order = []
    while len(order) < len(ids):
        available_cats = []
        for c in cats:
            lst = cat_to_ids[c]
            while ptr[c] < len(lst) and lst[ptr[c]] in selected:
                ptr[c] += 1
            if ptr[c] < len(lst):
                available_cats.append(c)
        if not available_cats:
            break

        c = min(
            available_cats,
            key=lambda k: (
                selected_counts[k] / max(1, totals[k]),
                selected_counts[k],
                tie_rank[k],
            ),
        )
        img_id = cat_to_ids[c][ptr[c]]
        ptr[c] += 1
        if img_id in selected:
            continue
        selected.add(img_id)
        order.append(img_id)
        for present in img_cats[img_id]:
            selected_counts[present] += 1

    order.extend([i for i in fallback if i not in selected])
    return order


class RepeatFactorDistributedSampler(Sampler):
    """Distributed image sampler that increases exposure to rare categories."""

    def __init__(self, dataset, threshold, num_replicas=1, rank=0, seed=0):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("repeat_factor_threshold must be in (0, 1]")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")

        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = (len(dataset) + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

        image_categories = []
        category_counts = {}
        for image_id in dataset.ids:
            categories = {
                int(annotation["category_id"])
                for annotation in dataset._ann_map.get(str(image_id), [])
                if annotation.get("iscrowd", 0) == 0
            }
            image_categories.append(categories)
            for category in categories:
                category_counts[category] = category_counts.get(category, 0) + 1

        image_count = max(1, len(image_categories))
        category_factors = {
            category: max(1.0, (threshold * image_count / count) ** 0.5)
            for category, count in category_counts.items()
        }
        self.weights = torch.tensor(
            [max((category_factors[c] for c in categories), default=1.0)
             for categories in image_categories],
            dtype=torch.double,
        )

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=generator
        ).tolist()
        self.epoch += 1
        return iter(indices[self.rank:self.total_size:self.num_replicas])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

def make_coco(
    transform=None,
    batch_size=2,
    collator=collate_detection,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    root_path=None,
    image_folder="coco",
    image_dir=None,
    training=True,
    drop_last=True,
    hflip_prob=0.5,
    color_jitter_strength=0.0,
    repeat_factor_threshold=None,
    split=None,
    **kwargs,
):
    """`transform` is ignored: detection preprocessing lives in the detector.

    `split` may be one of `train2017`, `val2017`, or `test2017`.
    If omitted, the legacy behavior is preserved: `train2017` for training and
    `val2017` for evaluation.
    """
    if split is None:
        split = "train2017" if training else "val2017"
    split = str(split)
    root = os.path.join(root_path, image_folder)
    ann_file = os.path.join(root, "annotations", f"instances_{split}.json")
    if not os.path.isfile(ann_file):
        raise FileNotFoundError(f"COCO annotations not found for split '{split}': {ann_file}")
    if image_dir is None:
        image_dir = os.path.join(root, split)
    elif not os.path.isabs(image_dir):
        image_dir = os.path.join(root_path, image_dir)
    dataset = CocoDetectionDataset(
        img_folder=image_dir,
        ann_file=ann_file,
        train=training,
        hflip_prob=hflip_prob,
        color_jitter_strength=color_jitter_strength,
    )

    # Reproducible nested labeled subsets for label-efficiency experiments.
    # With the same subset_seed, 1% is a prefix of 5%, 5% of 10%, etc.
    label_fraction = float(kwargs.get("label_fraction", 1.0))
    subset_seed = int(kwargs.get("subset_seed", 0))
    subset_strategy = str(kwargs.get("subset_strategy", "random_nested"))
    if training and label_fraction < 1.0:
        if not (0.0 < label_fraction <= 1.0):
            raise ValueError("label_fraction must be in (0, 1]")
        if subset_strategy == "class_balanced_nested":
            ordered_ids = _class_balanced_nested_order(dataset, subset_seed)
        elif subset_strategy == "random_nested":
            g = torch.Generator().manual_seed(subset_seed)
            perm = torch.randperm(len(dataset.ids), generator=g).tolist()
            ordered_ids = [dataset.ids[i] for i in perm]
        else:
            raise ValueError(
                "subset_strategy must be 'random_nested' or 'class_balanced_nested'"
            )
        keep_n = max(1, int(round(len(dataset.ids) * label_fraction)))
        dataset.ids = ordered_ids[:keep_n]
        logger.info(
            f"Using labeled subset: {keep_n} images ({100*label_fraction:.1f}%), "
            f"seed={subset_seed}, strategy={subset_strategy}"
        )

    logger.info(f"MS-COCO {split} created: {len(dataset)} images")
    if training and repeat_factor_threshold is not None:
        dist_sampler = RepeatFactorDistributedSampler(
            dataset,
            threshold=float(repeat_factor_threshold),
            num_replicas=world_size,
            rank=rank,
            seed=subset_seed,
        )
        logger.info(
            f"Using repeat-factor sampling with threshold={repeat_factor_threshold}"
        )
    else:
        dist_sampler = torch.utils.data.distributed.DistributedSampler(
            dataset=dataset, num_replicas=world_size, rank=rank, shuffle=training)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator if collator is not None else collate_detection,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=False)
    return dataset, data_loader, dist_sampler
