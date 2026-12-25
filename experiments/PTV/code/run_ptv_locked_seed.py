import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
BASE = Path(os.environ.get("PTV_BASE", ".")).resolve()
PREFIX = 'nnUNet_results_PTV_MONAI_DynUNet_Res_'
SEEDS = (42, 52, 2026)
SUFFIX = '_Student4Stage_1of8_VoxelMean_Alpha05'
DATA = 'Dataset501_PTV78'
METHODS = dict(Teacher='MONAITeacher', Student='MONAIStudent')

def fixed(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f'Configuration changed: {path}')
    else:
        with path.open('xb') as f:
            f.write(data)

def result_root(seed, method):
    if seed == 2026:
        suffix = {"Teacher": "Fold2_Seed2026_AllMethods",
                  "Student": "Seed2026_Student4Stage_1of8"}[method]
    else:
        suffix = f"Seed{seed}" + SUFFIX
    return BASE / (PREFIX + suffix)


def run(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    prep = BASE / 'nnUNet_preprocessed' / DATA
    exe = shutil.which('nnUNetv2_train')
    if not exe:
        raise FileNotFoundError('nnUNetv2_train missing from the active environment')
    exe = Path(exe)
    if not exe.is_file():
        raise FileNotFoundError(exe)
    files = [Path(__file__).resolve().parent / ('nnUNetTrainer_PTV_' + n + '.py') for n in ('Distill', 'MONAIDynUNet')]
    dist, dyn = [p.read_text(encoding='utf-8-sig') for p in files]
    for token in ('alpha_hard = 0.5', 'temperature = 1.0', 'teacher_probs.flip(1)', 'valid.sum().clamp_min(1)'):
        if token not in dist:
            raise ValueError('Check 2026 trainer: ' + token)
    for token in ['PTV_FIXED_SEED', 'res_block=True', 'width_divisor = 8', 'num_stages = 4', 'num_stages = 6'] + ['class nnUNetTrainer_PTV' + v + '100(' for v in METHODS.values()]:
        if token not in dyn:
            raise ValueError('Check 2026 architecture: ' + token)
    splits = json.loads((prep / 'splits_final.json').read_text(encoding='utf-8-sig'))
    if len(splits) != 3:
        raise ValueError('Expected 3 folds')
    plan = json.loads((prep / 'nnUNetPlans.json').read_text(encoding='utf-8-sig'))
    archived = json.loads(Path(__file__).with_name('nnUNetPlans.json').read_text(encoding='utf-8-sig'))
    if plan['configurations']['3d_fullres'] != archived['configurations']['3d_fullres']:
        raise ValueError('Different 3d_fullres plan')
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files + [prep / 'splits_final.json', prep / 'nnUNetPlans.json', prep / 'dataset.json']}
    config = json.dumps(manifest, indent=2).encode()
    fixed(BASE / 'PTV_formal_42_52_2026.lock.json', config)
    environments = {}
    for method in METHODS:
        root = result_root(seed, method)
        custom = root / 'trainers'
        custom.mkdir(parents=True, exist_ok=True)
        fixed(root / 'config.lock.json', config)
        for p in files:
            fixed(custom / p.name, p.read_bytes())
        env = dict(os.environ, nnUNet_raw=str(BASE / 'nnUNet_raw'),
                   nnUNet_preprocessed=str(prep.parent), nnUNet_results=str(root),
                   nnUNet_extTrainer=str(custom), PYTHONPATH=str(custom),
                   PTV_FIXED_SEED=str(seed), PYTHONUTF8='1', PYTHONUNBUFFERED='1',
                   nnUNet_compile='false', nnUNet_n_proc_DA='8')
        env.pop('NNUNET_TEACHER_CHECKPOINT', None)
        environments[method] = root, custom, env
        print('Seed', seed, method, 'Results', root, flush=True)
    scores = {m: [] for m in METHODS}
    for fold in range(3):
        for m, v in METHODS.items():
            root, custom, env = environments[m]
            name = 'nnUNetTrainer_PTV' + v + '100'
            d = root / DATA / (name + '__nnUNetPlans__3d_fullres') / f'fold_{fold}'
            summary = d / 'validation' / 'summary.json'
            final = d / 'checkpoint_final.pth'
            if not (summary.is_file() and final.is_file()):
                args = [str(exe), '501', '3d_fullres', str(fold), '-tr', name]
                if final.exists():
                    args.append('--val')
                elif (d / 'checkpoint_latest.pth').is_file():
                    args.append('--c')
                print('START', seed, fold, m, *args[6:], flush=True)
                subprocess.run(args, cwd=custom, env=env, check=True)
            if not final.is_file():
                raise FileNotFoundError(final)
            debug = json.loads((d / 'debug.json').read_text(encoding='utf-8-sig'))
            keys = ('batch_size', 'num_epochs', 'num_iterations_per_epoch', 'num_val_iterations_per_epoch')
            if [int(debug[k]) for k in keys] != [2, 100, 250, 50] or float(debug['weight_decay']) != 3e-5:
                raise ValueError(f'Training settings differ for seed {seed} fold {fold} {m}')
            if m == 'Teacher':
                if not (d / 'checkpoint_best.pth').is_file():
                    raise FileNotFoundError(d / 'checkpoint_best.pth')
            j = json.loads(summary.read_text(encoding='utf-8-sig'))
            ids = {Path(x['reference_file']).name.split('.')[0] for x in j['metric_per_case']}
            if ids != set(splits[fold]['val']):
                raise ValueError(f'Validation cases differ for fold {fold} {m}')
            dice = float(j['foreground_mean']['Dice'])
            if not math.isfinite(dice):
                raise ValueError('Invalid Dice')
            scores[m].append(dice)
            print(f'{m} fold {fold} Dice={dice:.6f}', flush=True)
    for m, vals in scores.items():
        print(f'{m:8} ' + ' '.join((f'{v:.6f}' for v in vals)) + f' mean={sum(vals) / 3:.6f}')
    print('DONE seed', seed)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=SEEDS)
    run(parser.parse_args().seed)
