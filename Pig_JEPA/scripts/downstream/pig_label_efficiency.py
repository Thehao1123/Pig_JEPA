"""Run nested label-fraction detection experiments from one COCO training set.

Usage:
  python scripts/downstream/pig_label_efficiency.py \
      --config configs/detection/Pig_behavior_vitb16_domainpretrain.yaml \
      --gpus 1 --seeds 0 1 2

Use `--gpus 0 1` to select physical GPU IDs 0 and 1. A single positive
value retains the legacy meaning of number of workers, e.g. `--gpus 2`.
"""
import argparse
import copy
import os
import subprocess
from pathlib import Path

import yaml


def resolve_gpu_selection(gpu_args):
    """Return torchrun worker count and child environment for --gpus values."""
    if len(gpu_args) > 1 or gpu_args[0] == 0:
        if any(gpu_id < 0 for gpu_id in gpu_args):
            raise ValueError('--gpus GPU IDs must be non-negative')
        if len(set(gpu_args)) != len(gpu_args):
            raise ValueError('--gpus GPU IDs must be unique')
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpu_args))
        return len(gpu_args), env

    num_gpus = gpu_args[0]
    if num_gpus < 1:
        raise ValueError('a single --gpus value must be a positive worker count')
    return num_gpus, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--gpus', nargs='+', type=int, default=['1'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--fractions', nargs='+', type=float,
                    default=[1.0, 0.5, 0.2, 0.1, 0.05, 0.01])
    args = ap.parse_args()

    try:
        num_gpus, env = resolve_gpu_selection(args.gpus)
    except ValueError as error:
        ap.error(str(error))

    with open(args.config, 'r') as f:
        base = yaml.safe_load(f)

    tmp_dir = Path('logs/generated_label_fraction_configs')
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        for frac in args.fractions:
            cfg = copy.deepcopy(base)
            cfg['data']['label_fraction'] = frac
            cfg['data']['subset_seed'] = seed
            cfg['opt']['global_seed'] = seed
            pct = f'{100*frac:g}'.replace('.', 'p')
            cfg['logging']['log_dir'] = f'logs/Pig_behavior_domainpretrain_{pct}pct_seed{seed}/'
            cfg['logging']['wandb']['run_name'] = f'pig_behavior_{pct}pct_seed{seed}'
            out = tmp_dir / f'pig_{pct}pct_seed{seed}.yaml'
            with open(out, 'w') as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            cmd = [
                'torchrun', '--standalone', f'--nproc-per-node={num_gpus}',
                'main.py', '--config_file', str(out), '--task', 'detection', '--distributed'
            ]
            print('RUN:', ' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True, env=env)


if __name__ == '__main__':
    main()
