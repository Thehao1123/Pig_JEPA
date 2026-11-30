"""Recursive unlabeled-image dataset for self-supervised JEPA pre-training."""

import os
from pathlib import Path
from logging import getLogger

from PIL import Image
import torch

logger = getLogger()

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


class UnlabeledImageDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.root = str(root)
        self.transform = transform
        self.samples = sorted(
            str(p) for p in Path(root).rglob('*')
            if p.is_file() and p.suffix.lower() in _IMG_EXTS
        )
        if not self.samples:
            raise FileNotFoundError(f"No images found recursively under: {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img = Image.open(self.samples[index]).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        # JEPA training never uses semantic labels.  A dummy scalar keeps the
        # batch structure compatible with the existing mask collator.
        return img, 0


def make_unlabeled_images(
    transform,
    batch_size,
    collator=None,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    root_path=None,
    image_folder=None,
    training=True,
    drop_last=True,
    **kwargs,
):
    image_root = os.path.join(root_path, image_folder) if image_folder else root_path
    dataset = UnlabeledImageDataset(image_root, transform=transform)
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,
        sampler=sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=False,
    )
    logger.info(f"Unlabeled image dataset created: {len(dataset)} images from {image_root}")
    return dataset, loader, sampler
