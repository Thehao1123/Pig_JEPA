"""Lightweight CPU tests for the Pig-JEPA additions.

Run from repository root:
    python tests/test_pigjepa.py
"""
import os
import sys
import tempfile
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.frameworks.pigjepa.attention import SelfGuidedAttention
from src.frameworks.pigjepa.pretrain import generate_pig_masks, predictive_objective
from src.dataset.coco import RepeatFactorDistributedSampler, build_category_label_maps
from src.utils.opt.scheduler import WarmupCosineLRSchedule
from src.utils.opt.optimzer import load_checkpoint


def build_attention():
    return SelfGuidedAttention(
        strategy="coherent_curriculum",
        depth=10,
        alpha=0.12,
        pool_window_size=3,
        region_num=5,
        semantic_weight=0.62,
        structural_weight=0.38,
        seed_diversity_weight=0.35,
        feature_affinity_weight=0.40,
        spatial_affinity_weight=0.35,
        priority_affinity_weight=0.25,
        spatial_sigma=0.32,
        curriculum_enabled=True,
        difficulty_start=0.15,
        difficulty_end=0.75,
    )


def test_regions_cover_once():
    torch.manual_seed(0)
    z = torch.randn(3, 196, 64)
    regions, info = build_attention()(
        z, z.mean(1, keepdim=True), progress=0.5, return_info=True
    )
    assert regions.shape == (3, 5, 196)
    assert torch.all(regions.sum(dim=1) == 1)
    assert regions.sum(dim=-1)[0].tolist() == [24.0, 24.0, 24.0, 24.0, 100.0]
    assert info["order"].shape == (3, 5)


def test_curriculum_moves_frontier():
    torch.manual_seed(1)
    z = torch.randn(2, 196, 48)
    attn = build_attention()
    _, early = attn(z, z.mean(1, keepdim=True), progress=0.0, return_info=True)
    _, late = attn(z, z.mean(1, keepdim=True), progress=1.0, return_info=True)
    assert torch.allclose(early["target_difficulty"], torch.full((2,), 0.15))
    assert torch.allclose(late["target_difficulty"], torch.full((2,), 0.75))


def test_pig_masks_are_progressive_and_numeric():
    n = 196
    regions = torch.zeros(2, 5, n)
    regions[:, 0, :24] = 1
    regions[:, 1, 24:48] = 1
    regions[:, 2, 48:72] = 1
    regions[:, 3, 72:96] = 1
    regions[:, 4, 96:] = 1
    context, target = generate_pig_masks(regions)
    visible = (context == 0).sum(1).view(2, 4)[0].tolist()
    assert visible == [24, 48, 72, 96]
    assert target.sum(1).view(2, 4)[0].tolist() == [24.0, 24.0, 24.0, 100.0]
    assert context.dtype.is_floating_point and target.dtype.is_floating_point


def test_dense_geometry_objective_backpropagates():
    torch.manual_seed(2)
    pred = torch.randn(6, 196, 32, requires_grad=True)
    target = torch.randn(6, 196, 32)
    target_mask = torch.zeros(6, 196)
    target_mask[:, 20:55] = 1
    context_mask = 1 - target_mask
    cfg = {
        "cosine_loss_weight": 0.15,
        "dense_geometry": {
            "multiscale_weight": 0.30,
            "pool_factors": [2, 4],
            "local_geometry_weight": 0.15,
            "context_relation_weight": 0.10,
            "warmup_ratio": 0.15,
        },
    }
    loss, parts = predictive_objective(
        pred, target, context_mask, target_mask, cfg, progress=0.5
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pred.grad).all()
    assert float(parts["multiscale"]) > 0


def test_scheduler_preserves_backbone_scale():
    p_backbone = torch.nn.Parameter(torch.tensor(1.0))
    p_head = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([
        {"params": [p_backbone], "lr": 1e-4, "lr_scale": 0.2},
        {"params": [p_head], "lr": 1e-4, "lr_scale": 1.0},
    ])
    sched = WarmupCosineLRSchedule(
        opt, warmup_steps=2, start_lr=0.0, ref_lr=1e-4, T_max=10, final_lr=1e-6
    )
    for _ in range(4):
        sched.step()
        ratio = opt.param_groups[0]["lr"] / opt.param_groups[1]["lr"]
        assert abs(ratio - 0.2) < 1e-8


def test_encoder_weights_checkpoint_starts_fresh_training_state():
    source = torch.nn.Linear(3, 2)
    encoder = torch.nn.Linear(3, 2)
    target_encoder = torch.nn.Linear(3, 2)
    predictor = torch.nn.Linear(3, 2)
    predictor_before = {key: value.clone() for key, value in predictor.state_dict().items()}
    optimizer = torch.optim.AdamW(encoder.parameters())

    with tempfile.NamedTemporaryFile(suffix=".pth") as checkpoint_file:
        torch.save(source.state_dict(), checkpoint_file.name)
        result = load_checkpoint(
            checkpoint_file.name,
            encoder,
            predictor,
            target_encoder,
            optimizer,
            object(),
            object(),
            object(),
            object(),
        )

    assert result[-1] == 1
    assert all(torch.equal(encoder.state_dict()[key], value) for key, value in source.state_dict().items())
    assert all(torch.equal(target_encoder.state_dict()[key], value) for key, value in source.state_dict().items())
    assert all(torch.equal(predictor.state_dict()[key], value) for key, value in predictor_before.items())
    assert optimizer.state == {}


def test_repeat_factor_sampler_oversamples_rare_categories_and_shards():
    class TinyDataset:
        ids = [str(index) for index in range(10)]
        _ann_map = {
            **{str(index): [{"category_id": 1}] for index in range(9)},
            "9": [{"category_id": 2}],
        }

        def __len__(self):
            return len(self.ids)

    dataset = TinyDataset()
    rank_samplers = [
        RepeatFactorDistributedSampler(dataset, 0.5, num_replicas=2, rank=rank, seed=17)
        for rank in range(2)
    ]
    shards = [list(sampler) for sampler in rank_samplers]
    assert all(len(shard) == 5 for shard in shards)
    assert rank_samplers[0].weights[9] > rank_samplers[0].weights[0]
    assert sum(index == 9 for shard in shards for index in shard) > 1

    repeated = RepeatFactorDistributedSampler(dataset, 0.5, seed=17)
    reconstructed = [index for step in zip(*shards) for index in step]
    assert list(repeated) == reconstructed


def test_coco_category_mapping_reserves_zero_for_background():
    category_to_label, label_to_category = build_category_label_maps([0, 3, 8, 3])
    assert category_to_label == {0: 1, 3: 2, 8: 3}
    assert label_to_category == {1: 0, 2: 3, 3: 8}
    assert category_to_label[0] != 0


if __name__ == "__main__":
    test_regions_cover_once()
    test_curriculum_moves_frontier()
    test_pig_masks_are_progressive_and_numeric()
    test_dense_geometry_objective_backpropagates()
    test_scheduler_preserves_backbone_scale()
    test_encoder_weights_checkpoint_starts_fresh_training_state()
    test_repeat_factor_sampler_oversamples_rare_categories_and_shards()
    test_coco_category_mapping_reserves_zero_for_background()
    print("All Pig-JEPA tests passed.")
