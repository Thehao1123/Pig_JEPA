# Pig-JEPA


## Setup

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Set `data.root_path` and `data.image_folder` in the desired configuration to
point to the unlabeled training images. Pre-training does not read behaviour
annotations.

## Pre-training

```bash
bash scripts/pretrain/pretrain_pigjepa.sh
```

The default script uses `configs/pigjepa/vitb16_in1k.yaml`. For unlabeled pig
images, use `configs/pigjepa/vitb16_pig_unlabeled.yaml`:

```bash
torchrun --standalone --nproc-per-node=1 main.py \
  --config_file configs/pigjepa/vitb16_pig_unlabeled.yaml \
  --task pretrain
```

## Pig-behaviour detection

Configure the pre-trained checkpoint in
`configs/detection/Pig_behavior_vitb16_domainpretrain.yaml`, then run:

```bash
python scripts/downstream/pig_label_efficiency.py \
  --config configs/detection/Pig_behavior_vitb16_domainpretrain.yaml \
  --gpus 1 \
  --seeds 0 1 2 \
  --fractions 1.0 0.5 0.2 0.1 0.05 0.01
```

See [PIG_JEPA_METHOD_GUIDE.md](PIG_JEPA_METHOD_GUIDE.md) for the method,
ablations, and evaluation recommendations.
