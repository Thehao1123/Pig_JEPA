# Pig-JEPA: Structure- and Curriculum-Guided JEPA Pretraining for Low-Label Pig Behavior Detection

> Pig-JEPA is a domain adaptation and methodological extension tailored for pig behavior detection, built upon the public JEPA implementation by Xiangteng He et al. (related paper: arXiv:2511.17354). Its goal is to align unlabeled pig image pretraining more closely with the **objectness, spatial structure, multi-scale representation, and low-label transferability** required by downstream behavior object detection. Upstream sources and related comparisons are explicitly retained in this document. Code innovations alone do not guarantee paper acceptance or inevitable performance gains on a dataset; final conclusions must be established through rigorous controls, multiple random seeds, and statistical testing.

## 1. Method Overview

The complete method is called **Pig-JEPA**. It consists of three core methodological modules along with several essential implementation fixes:

1. **HSSR: Hierarchical Semantic-Structural Region Mining**  
   Multi-layer EMA teacher feature fusion + semantic saliency + local structural discontinuity + spatially/semantically coherent region growing.
2. **DFCS: Difficulty-Frontier Curriculum Sequencing**  
   Instead of predicting in a fixed saliency order, it dynamically generates a per-image prediction sequence based on the semantic novelty between the currently visible context and candidate regions, coupled with training progress.
3. **DMSGR: Detection-Oriented Multi-Scale Geometric Relational Prediction**  
   In addition to regressing target tokens, it simultaneously preserves multi-scale region representations, local geometric topology, and target-context relationships.

Code entry points:

- `src/frameworks/pigjepa/attention.py`
- `src/frameworks/pigjepa/pretrain.py`
- `configs/pigjepa/vitb16_pig_unlabeled.yaml`

Downstream transfer-related fixes:

- `src/utils/opt/scheduler.py`
- `src/dataset/coco.py`
- `src/eval/detection.py`
- `configs/detection/Pig_behavior_vitb16_domainpretrain.yaml`

---

## 2. Innovation 1: HSSR (Hierarchical Semantic-Structural Region Mining)

### 2.1 Multi-Layer Teacher Feature Fusion

Extract patch representations from different layers of the EMA target encoder:

$$
\bar z_i = \mathrm{Norm}\left(\sum_{l \in \mathcal{L}} w_l \, \mathrm{Norm}(z_i^{(l)})\right)
$$

Default configuration:

```yaml
feature_depths: [3, 7, 10]
feature_depth_weights: [0.20, 0.30, 0.50]
```

This ensures region generation does not rely solely on single deep-layer semantics. Shallow-to-intermediate layers better preserve boundaries, limb positions, and posture geometry, while deeper layers capture pig body and behavior semantics.

### 2.2 Semantic Priority Term

Form an image-conditioned query using the mean of patch features in the current image:

$$
q = \frac{1}{N} \sum_i \bar z_i
$$

Semantic saliency:

$$
s_i = \mathrm{Norm}\left(\cos(q, \bar z_i)\right)
$$

### 2.3 Local Structural Discontinuity Term

For each patch, use the mean teacher representation of its $3 \times 3$ neighborhood as the local reference:

$$
g_i = 1 - \cos\left(\bar z_i, \mathrm{Avg}_{j \in \mathcal{N}(i)} \bar z_j\right)
$$

This tends to highlight pig body contours, limb variations, and head-trough interaction boundaries, rather than focusing solely on high-semantic center regions.

Joint priority map:

$$
p_i = \mathrm{Norm}(\lambda_s s_i + \lambda_g g_i)
$$

Default: `semantic_weight=0.62, structural_weight=0.38`.

### 2.4 Spatially and Semantically Coherent Region Growing

The previous simple saliency top-$k$ binning easily produced spatially scattered patch sets. This version first selects diverse seeds and then grows regions based on a three-term joint score:

$$
A_i = \alpha_p p_i + \alpha_f \mathrm{sim}(z_i, z_{\text{seed}}) + \alpha_x \exp\left(-\frac{\|x_i - x_{\text{seed}}\|^2}{2\sigma^2}\right)
$$

Meanwhile, new seeds apply **feature + spatial diversity suppression** against already selected seeds, preventing multiple regions from collapsing onto the same body part of the same pig.

Corresponding implementation: `SelfGuidedAttention._semantic_structural_priority()`, `_coherent_regions()`.

### Why It Is Better Suited for Pig Behavior Detection Than "Attention Top-k"

Pig behavior categories are rarely determined by a single most salient region; rather, they are jointly defined by "pig body + head position + limb posture + spatial relationships with troughs/drinkers/other pigs." HSSR aims to endow pretraining target regions with stronger objectness and spatial continuity.

---

## 3. Innovation 2: DFCS (Difficulty-Frontier Curriculum Sequencing)

This project builds upon Pig-JEPA's idea of predicting regions in order of importance, and further makes the **prediction order adapt dynamically to both the training stage and each individual image**.

### 3.1 Region Prototypes and Context Prototype

Region prototype:

$$
r_k = \mathrm{Norm}\left(\frac{\sum_i m_{k,i} \bar z_i}{\sum_i m_{k,i}}\right)
$$

The already visible regions form the context prototype $c_t$. The semantic novelty of a candidate region relative to the current context is defined as:

$$
d_k = \frac{1 - \cos(r_k, c_t)}{2}
$$

### 3.2 Difficulty Frontier Moving with Training

Let the normalized training progress be $\tau \in [0, 1]$:

$$
\delta(\tau) = \delta_0 + \tau(\delta_1 - \delta_0)
$$

Default schedule: from $0.15$ to $0.75$.

Candidate region selection:

$$
k^* = \arg\max_k \left[-|d_k - \delta(\tau)| + \eta I_k\right]
$$

where $I_k$ is the HSSR importance of that region.

Intuition:

- Early training: favors regions that are semantically related to the current context and easier to predict;
- Late training: gradually shifts the prediction frontier toward more "unfamiliar/harder" regions;
- Since region prototypes vary across images, the sequence is dynamically generated per image rather than following a fixed $R_1 \to R_2 \to R_3$ order.

Background/remaining regions are fixed at the very end to prevent large background areas from dominating the early curriculum.

Corresponding implementation: `SelfGuidedAttention._curriculum_reorder()`.

---

## 4. Innovation 3: DMSGR (Detection-Oriented Multi-Scale Geometric Relational Prediction)

Traditional JEPA primarily performs point-to-point regression on masked token latents. Object detection additionally requires **cross-scale consistency, local geometric relationships, and relative contextual relationships**.

Total loss:

$$
\mathcal{L} = \mathcal{L}_{\text{bal}} + \eta_c \mathcal{L}_{\text{cos}} + \rho(\tau)\left(\beta_m \mathcal{L}_{\text{ms}} + \beta_g \mathcal{L}_{\text{geo}} + \beta_r \mathcal{L}_{\text{rel}}\right)
$$

where $\rho(\tau)$ is a warm-up ramp to prevent auxiliary losses from being too strong early in training.

### 4.1 Region-Balanced Token Regression

The original implementation averaged directly over all target patches. Because the final large background region contains far more patches than any individual foreground region, it dominated the loss.

This version first averages within each mask/region individually, and then averages across regions:

$$
\mathcal{L}_{\text{bal}} = \frac{1}{R} \sum_r \frac{1}{|M_r|} \sum_{i \in M_r} \mathrm{SmoothL1}(\hat z_i, z_i)
$$

This ensures each progressive step receives a fairer weight.

### 4.2 Multi-Scale Masked Latent Prediction

Perform normalized pooling on both predicted representations and teacher representations according to the target mask, and compare them across multiple scales:

$$
\tilde z_s = \frac{\mathrm{Pool}_s(m \odot z)}{\mathrm{Pool}_s(m) + \epsilon}
$$

Default scale factors are `[2, 4]`, simulating the multi-scale spatial support required by FPN in object detection.

### 4.3 Local Geometry Topology

Compare the latent affinity of adjacent target patches along horizontal, vertical, and both diagonal directions:

$$
\mathcal{L}_{\text{geo}} = \sum_{(i,j) \in \mathcal{E}} \left|\cos(\hat z_i, \hat z_j) - \cos(z_i, z_j)\right|_{\text{smooth-L1}}
$$

The objective is for predictions not only to "resemble teacher tokens," but also to preserve the local relational structure of pig posture and boundaries.

### 4.4 Target-Context Relational Consistency

Use the teacher's visible context prototype as a reference to constrain the relative similarity between the predicted target and the context:

$$
\mathcal{L}_{\text{rel}} = \sum_{i \in M} \left|\cos(\hat z_i, c) - \cos(z_i, c)\right|_{\text{smooth-L1}}
$$

Corresponding implementation:

- `masked_multiscale_loss()`
- `masked_local_geometry_loss()`
- `masked_context_relation_loss()`
- `predictive_objective()`

---

## 5. Key Implementation Fixes

While these are not the primary paper innovations, leaving them unfixed would directly undermine the experimental results of the methods above.

### 5.1 Pig-JEPA Cumulative Context Off-by-One

Now strictly enforces:

- target $R_2$: context $= R_1$
- target $R_3$: context $= R_1 \cup R_2$
- target $R_4$: context $= R_1 \cup R_2 \cup R_3$
- target $R_5$: context $= R_1 \cup R_2 \cup R_3 \cup R_4$

### 5.2 Batch/Mask Dimension Misalignment in Random JEPA Masks

`indices_to_binary_mask()` outputs shape `(Nmask, B, N)`. The original code used `.transpose(1, 2)` followed by reshape, which broke image-major alignment. This version replaces it with:

```python
.permute(1, 0, 2).reshape(-1, N)
```

### 5.3 Pig-JEPA Masks Changed to Numeric 0/1

Newer versions of PyTorch disallow `1 - bool_tensor`, and the predictor internally requires numeric masks. `generate_pig_masks()` now returns float `0/1` tensors.

### 5.4 Silent Failure of Backbone LR Scaling in Low-Label Detection

The original `WarmupCosineLRSchedule` overwrote all parameter groups with the same learning rate at every step, causing:

```yaml
backbone_lr_scale: 0.2
```

to become ineffective after the very first scheduler step. The scheduler now preserves the `lr_scale` of each optimizer parameter group.

This is particularly critical for $1\%$–$20\%$ label regimes, where an excessively large learning rate rapidly degrades pretrained representations.

### 5.5 `vit_tiny/small` Predictor `embed_dim` Initialization Bug

`init_model()` previously passed `emb_dim=` to the predictor, whereas the predictor's actual parameter name is `embed_dim=`. ViT-Base happened to default to 768, which masked the issue; this has now been fixed.

---

## 6. Enhanced Low-Label Experimental Protocol

### 6.1 Class-Balanced Nested Label Subsets

Configuration:

```yaml
subset_strategy: class_balanced_nested
```

Under the same random seed, the $1\%$ subset is a prefix of the $5\%$ subset, and the $5\%$ subset is a prefix of the $10\%$ subset, while ensuring rare behaviors remain covered even under extreme label scarcity. Compared to purely random image subsets, this yields lower variance and fairer comparisons in low-label experiments.

### 6.2 Per-Class AP

For datasets with $\le 20$ classes, detection evaluation additionally logs per-behavior metrics:

- `AP_box_class_xxx`
- `AP_mask_class_xxx`

This helps verify whether improvements come from genuinely difficult behaviors rather than being dominated by a single majority class.

---

## 7. Default Pretraining Configuration

File:

`configs/pigjepa/vitb16_pig_unlabeled.yaml`

Run command:

```bash
torchrun --standalone --nproc-per-node=1 main.py \
  --config_file configs/pigjepa/vitb16_pig_unlabeled.yaml \
  --task pretrain
```

Modify the paths first:

```yaml
data:
  root_path: /your/data/root
  image_folder: Pig_all/train2017
```

No behavior labels are read during the pretraining stage.

---

## 8. Downstream Low-Label Behavior Detection

File:

`configs/detection/Pig_behavior_vitb16_domainpretrain.yaml`

By default, pretrained weights load `target_encoder` from:

```text
logs/pretrain_pigjepa_vitb16_pig_unlabeled/checkpoints/pigjepa_vit_base_latest.pth
```

Low-label experiment command:

```bash
python scripts/downstream/pig_label_efficiency.py \
  --config configs/detection/Pig_behavior_vitb16_domainpretrain.yaml \
  --gpus 1 \
  --seeds 0 1 2 \
  --fractions 1.0 0.5 0.2 0.1 0.05 0.01
```

It is recommended to report at least 3 seeds for the main table, and 5 seeds for the $5\%$ and $1\%$ regimes.

---

## 9. Provided Pretraining Ablation Configurations

Directory: `configs/pigjepa/ablations/`

### A0 — Repaired Ranked Upstream Baseline

`pig_A0_ranked_baseline.yaml`

- Single-layer saliency
- Ranked region bins
- No curriculum sequencing
- No DMSGR
- Retains essential bug fixes

### A1 — + HSSR

`pig_A1_semantic_structural.yaml`

- Multi-layer features
- Semantic + structural priority
- Coherent diverse regions
- Fixed generation order

### A2 — + DFCS

`pig_A2_curriculum.yaml`

- HSSR
- Difficulty-frontier dynamic curriculum
- No DMSGR

### A3 — Full Pig-JEPA

`pig_A3_full_pigjepa.yaml`

- HSSR + DFCS + DMSGR

It is recommended to run $A_0 \to A_1 \to A_2 \to A_3$ using the exact same unlabeled dataset, epochs, batch size, and seeds, followed by fine-tuning on the identical $10\%$, $5\%$, and $1\%$ labeled prefixes.

---

## 10. Testing

Added test suite:

```bash
python tests/test_pigjepa.py
```