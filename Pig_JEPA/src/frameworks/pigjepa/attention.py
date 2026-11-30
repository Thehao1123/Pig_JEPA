"""Attention-guided region discovery for Pig-JEPA.

This module deliberately has no learnable parameters.  Regions are mined from the
EMA target encoder, so the region curriculum evolves with the representation while
remaining outside the gradient path.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfGuidedAttention(nn.Module):
    """Semantic-Structural Coherent Region Mining + curriculum sequencing.

    Compared with the original Pig-JEPA saliency partition, this implementation
    adds three properties that are important for dense agricultural transfer:

    1. **Semantic-structural priority**: patch importance combines global semantic
       relevance and local feature discontinuity, retaining both animal identity
       cues and posture/boundary cues.
    2. **Coherent, diverse regions**: each foreground region grows around a
       diversity-selected seed using feature and spatial affinity instead of taking
       arbitrary bins from a global top-k ranking.
    3. **Difficulty-adaptive order**: after the most informative anchor is chosen,
       the remaining regions are greedily ordered according to a target semantic
       novelty that increases during pre-training.  Early training therefore
       predicts context-related regions; later training progressively exposes the
       predictor to more novel regions.  The residual/background region is kept
       last.

    Mask convention is unchanged: returned regions are one-hot/disjoint binary
    memberships with shape ``(B, region_num, N)``.
    """

    def __init__(
        self,
        strategy: str,
        depth: int,
        alpha: float,
        pool_window_size: int,
        region_num: int,
        semantic_weight: float = 0.65,
        structural_weight: float = 0.35,
        seed_diversity_weight: float = 0.35,
        feature_affinity_weight: float = 0.40,
        spatial_affinity_weight: float = 0.35,
        priority_affinity_weight: float = 0.25,
        spatial_sigma: float = 0.35,
        curriculum_enabled: bool = True,
        difficulty_start: float = 0.15,
        difficulty_end: float = 0.75,
        curriculum_strength: float = 1.0,
        curriculum_importance_weight: float = 0.25,
        eps: float = 1.0e-6,
        **_: dict,
    ):
        super().__init__()
        self.strategy = strategy
        self.depth = int(depth)
        self.alpha = float(alpha)
        self.pool_window_size = int(pool_window_size)
        self.region_num = int(region_num)

        self.semantic_weight = float(semantic_weight)
        self.structural_weight = float(structural_weight)
        self.seed_diversity_weight = float(seed_diversity_weight)
        self.feature_affinity_weight = float(feature_affinity_weight)
        self.spatial_affinity_weight = float(spatial_affinity_weight)
        self.priority_affinity_weight = float(priority_affinity_weight)
        self.spatial_sigma = float(spatial_sigma)

        self.curriculum_enabled = bool(curriculum_enabled)
        self.difficulty_start = float(difficulty_start)
        self.difficulty_end = float(difficulty_end)
        self.curriculum_strength = float(curriculum_strength)
        self.curriculum_importance_weight = float(curriculum_importance_weight)
        self.eps = float(eps)

        if self.region_num < 2:
            raise ValueError("region_num must be >= 2")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.spatial_sigma <= 0:
            raise ValueError("spatial_sigma must be > 0")

    @staticmethod
    def _grid_side(n: int) -> int:
        side = int(round(n ** 0.5))
        if side * side != n:
            raise ValueError(
                f"Semantic-structural region mining requires a square patch grid; got N={n}."
            )
        return side

    def _normalize_map(self, x: torch.Tensor) -> torch.Tensor:
        x_min = x.amin(dim=1, keepdim=True)
        x_max = x.amax(dim=1, keepdim=True)
        return (x - x_min) / (x_max - x_min + self.eps)

    def _smooth(self, x: torch.Tensor) -> torch.Tensor:
        b, n = x.shape
        side = self._grid_side(n)
        if self.pool_window_size <= 1:
            return x
        k = self.pool_window_size
        if k % 2 == 0:
            k += 1
        y = x.view(b, 1, side, side)
        y = F.avg_pool2d(y, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
        return y.flatten(1)

    def _semantic_structural_priority(
        self, z: torch.Tensor, query_z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return priority, semantic saliency and local structural contrast."""
        b, n, d = z.shape
        side = self._grid_side(n)
        z = F.normalize(z, dim=-1)
        query_z = F.normalize(query_z, dim=-1)

        semantic = torch.matmul(query_z, z.transpose(1, 2)).squeeze(1)
        semantic = self._normalize_map(semantic)

        # Local feature discontinuity.  Animal outlines, limb configuration and
        # interaction boundaries tend to exhibit larger feature contrast than
        # homogeneous floor/wall regions.
        z_map = z.transpose(1, 2).reshape(b, d, side, side)
        local_mean = F.avg_pool2d(z_map, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        local_mean = F.normalize(local_mean.flatten(2).transpose(1, 2), dim=-1)
        structural = 1.0 - (z * local_mean).sum(dim=-1)
        structural = self._normalize_map(structural)

        denom = self.semantic_weight + self.structural_weight + self.eps
        priority = (
            self.semantic_weight * semantic + self.structural_weight * structural
        ) / denom
        priority = self._smooth(priority)
        priority = self._normalize_map(priority)
        return priority, semantic, structural


    def _ranked_regions(self, saliency: torch.Tensor) -> torch.Tensor:
        """Legacy Pig-style balanced saliency bins for clean ablations."""
        b, n = saliency.shape
        fg_regions = self.region_num - 1
        per_region = max(1, int(round(self.alpha * n)))
        if fg_regions * per_region >= n:
            per_region = max(1, (n - 1) // fg_regions)
        order = saliency.argsort(dim=1, descending=True)
        regions = torch.zeros(
            (b, self.region_num, n), device=saliency.device, dtype=torch.bool
        )
        used = torch.zeros((b, n), device=saliency.device, dtype=torch.bool)
        for ridx in range(fg_regions):
            start = ridx * per_region
            idx = order[:, start:start + per_region]
            regions[:, ridx].scatter_(1, idx, True)
            used |= regions[:, ridx]
        regions[:, -1] = ~used
        return regions.float()

    def _coordinates(self, side: int, device, dtype) -> torch.Tensor:
        axis = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack([yy, xx], dim=-1).reshape(-1, 2)

    def _coherent_regions(
        self, z: torch.Tensor, priority: torch.Tensor
    ) -> torch.Tensor:
        """Mine balanced foreground regions with semantic/spatial coherence."""
        b, n, _ = z.shape
        side = self._grid_side(n)
        fg_regions = self.region_num - 1
        per_region = max(1, int(round(self.alpha * n)))
        if fg_regions * per_region >= n:
            per_region = max(1, (n - 1) // fg_regions)

        z_norm = F.normalize(z, dim=-1)
        coords = self._coordinates(side, z.device, z.dtype)
        coords_b = coords.unsqueeze(0).expand(b, -1, -1)

        regions = torch.zeros(
            (b, self.region_num, n), device=z.device, dtype=torch.bool
        )
        available = torch.ones((b, n), device=z.device, dtype=torch.bool)
        previous_seed_feats = []
        previous_seed_coords = []

        neg_inf = torch.finfo(priority.dtype).min
        batch_idx = torch.arange(b, device=z.device)

        for ridx in range(fg_regions):
            seed_score = priority.clone()
            if previous_seed_feats:
                seed_feats = torch.stack(previous_seed_feats, dim=1)  # B,K,D
                max_sim = torch.einsum("bnd,bkd->bnk", z_norm, seed_feats).amax(dim=-1)
                feature_diversity = (1.0 - max_sim).clamp_min(0.0) * 0.5

                seed_coords = torch.stack(previous_seed_coords, dim=1)  # B,K,2
                spatial_dist = torch.cdist(coords_b, seed_coords).amin(dim=-1)
                # max grid distance is sqrt(8) in [-1,1]^2
                spatial_diversity = (spatial_dist / (8.0 ** 0.5)).clamp(0.0, 1.0)
                diversity = 0.5 * (feature_diversity + spatial_diversity)
                seed_score = seed_score + self.seed_diversity_weight * diversity

            seed_score = seed_score.masked_fill(~available, neg_inf)
            seed_idx = seed_score.argmax(dim=1)
            seed_feat = z_norm[batch_idx, seed_idx]
            seed_coord = coords_b[batch_idx, seed_idx]

            feature_affinity = (
                torch.einsum("bnd,bd->bn", z_norm, seed_feat) + 1.0
            ) * 0.5
            dist2 = ((coords_b - seed_coord.unsqueeze(1)) ** 2).sum(dim=-1)
            spatial_affinity = torch.exp(
                -dist2 / (2.0 * self.spatial_sigma * self.spatial_sigma)
            )

            cluster_score = (
                self.priority_affinity_weight * priority
                + self.feature_affinity_weight * feature_affinity
                + self.spatial_affinity_weight * spatial_affinity
            )
            cluster_score = cluster_score.masked_fill(~available, neg_inf)
            selected = cluster_score.topk(k=per_region, dim=1, largest=True).indices
            regions[:, ridx].scatter_(1, selected, True)
            available &= ~regions[:, ridx]

            previous_seed_feats.append(seed_feat)
            previous_seed_coords.append(seed_coord)

        regions[:, -1] = available
        return regions.float()

    def _curriculum_reorder(
        self,
        regions: torch.Tensor,
        z: torch.Tensor,
        priority: torch.Tensor,
        progress: float,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Order foreground regions with a progressive semantic-novelty curriculum."""
        b, r, n = regions.shape
        fg = r - 1
        z_norm = F.normalize(z, dim=-1)
        counts = regions.sum(dim=-1).clamp_min(1.0)
        prototypes = torch.einsum("brn,bnd->brd", regions, z_norm) / counts.unsqueeze(-1)
        prototypes = F.normalize(prototypes, dim=-1)
        importance = torch.einsum("brn,bn->br", regions, priority) / counts

        if not self.curriculum_enabled or fg <= 1:
            order = torch.arange(r, device=regions.device).view(1, r).expand(b, -1)
            return regions, {
                "order": order,
                "importance": importance,
                "target_difficulty": regions.new_full((b,), self.difficulty_start),
            }

        target_difficulty = self.difficulty_start + float(progress) * (
            self.difficulty_end - self.difficulty_start
        )
        target_difficulty = max(0.0, min(1.0, target_difficulty))

        fg_importance = importance[:, :fg]
        anchor = fg_importance.argmax(dim=1)
        selected = torch.zeros((b, fg), device=regions.device, dtype=torch.bool)
        selected.scatter_(1, anchor.unsqueeze(1), True)
        order_parts = [anchor]

        batch_idx = torch.arange(b, device=regions.device)
        context_proto = prototypes[batch_idx, anchor]
        context_proto = F.normalize(context_proto, dim=-1)
        neg_inf = torch.finfo(z.dtype).min

        for _step in range(1, fg):
            cosine_to_context = torch.einsum(
                "brd,bd->br", prototypes[:, :fg], context_proto
            )
            novelty = ((1.0 - cosine_to_context) * 0.5).clamp(0.0, 1.0)

            # Highest score lies near the current curriculum frontier.  The
            # importance term prevents semantically irrelevant regions from being
            # chosen only because their novelty happens to match the frontier.
            frontier_fit = -(novelty - target_difficulty).abs()
            score = (
                self.curriculum_strength * frontier_fit
                + self.curriculum_importance_weight * fg_importance
            )
            score = score.masked_fill(selected, neg_inf)
            nxt = score.argmax(dim=1)
            order_parts.append(nxt)
            selected.scatter_(1, nxt.unsqueeze(1), True)

            # A normalized running semantic context represents everything already
            # visible in the sequential prediction chain.
            next_proto = prototypes[batch_idx, nxt]
            context_proto = F.normalize(context_proto + next_proto, dim=-1)

        bg = torch.full_like(anchor, fg)
        order_parts.append(bg)
        order = torch.stack(order_parts, dim=1)  # B,R
        gather_idx = order.unsqueeze(-1).expand(-1, -1, n)
        ordered = torch.gather(regions, dim=1, index=gather_idx)

        return ordered, {
            "order": order,
            "importance": importance,
            "target_difficulty": regions.new_full((b,), target_difficulty),
        }

    def forward(
        self,
        z: torch.Tensor,
        query_z: torch.Tensor,
        progress: float = 0.0,
        return_info: bool = False,
    ):
        """Mine and order discriminative regions.

        ``ranked_similarity`` keeps the prior ranked-saliency behavior for a
        controlled ablation. ``semantic_structural`` enables coherent region
        mining without dynamic reordering. ``coherent_curriculum`` enables the
        full Pig-JEPA mechanism.
        """
        supported = {
            "similarity",
            "ranked_similarity",
            "semantic_structural",
            "coherent_curriculum",
        }
        if self.strategy not in supported:
            raise NotImplementedError(f"Strategy {self.strategy} is not implemented.")

        if self.strategy in {"similarity", "ranked_similarity"}:
            z_norm = F.normalize(z, dim=-1)
            q_norm = F.normalize(query_z, dim=-1)
            semantic = torch.matmul(q_norm, z_norm.transpose(1, 2)).squeeze(1)
            semantic = self._normalize_map(self._smooth(semantic))
            regions = self._ranked_regions(semantic)
            order = torch.arange(self.region_num, device=z.device).view(1, -1).expand(z.size(0), -1)
            info = {
                "order": order,
                "importance": torch.einsum("brn,bn->br", regions, semantic)
                              / regions.sum(-1).clamp_min(1.0),
                "target_difficulty": z.new_full((z.size(0),), self.difficulty_start),
                "priority": semantic,
                "semantic": semantic,
                "structural": torch.zeros_like(semantic),
            }
            return (regions, info) if return_info else regions

        priority, semantic, structural = self._semantic_structural_priority(z, query_z)
        regions = self._coherent_regions(z, priority)

        if self.strategy == "coherent_curriculum":
            regions, info = self._curriculum_reorder(regions, z, priority, progress)
        else:
            b = z.size(0)
            order = torch.arange(self.region_num, device=z.device).view(1, -1).expand(b, -1)
            counts = regions.sum(-1).clamp_min(1.0)
            importance = torch.einsum("brn,bn->br", regions, priority) / counts
            info = {
                "order": order,
                "importance": importance,
                "target_difficulty": z.new_full((b,), self.difficulty_start),
            }

        if return_info:
            info.update(
                {
                    "priority": priority,
                    "semantic": semantic,
                    "structural": structural,
                }
            )
            return regions, info
        return regions

