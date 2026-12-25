from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
CACHE = ROOT
DATA_ROOT = (ROOT / 'data').resolve()
ALL_METHODS = ('teacher', 'student', 'kd', 'ctkd', 'label', 'dkd', 'takd')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--folds', default='1')
    ap.add_argument('--methods', default='teacher')
    ap.add_argument('--label-noise', type=float, default=0.05, choices=[0.05])
    ap.add_argument('--noise-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=20)
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(',') if x.strip()]
    methods = [x.strip() for x in args.methods.split(',') if x.strip()]
    unknown = set(methods) - set(ALL_METHODS)
    if unknown:
        raise SystemExit(f'Unknown methods: {sorted(unknown)}')
    status_path = ROOT / 'run_status.json'
    status = {'state': 'running', 'seed': args.seed, 'folds': folds, 'methods': methods, 'label_noise': args.label_noise, 'noise_seed': args.noise_seed, 'completed': 0, 'total': len(folds) * len(methods), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    for fold in folds:
        fold_root = ROOT / f'seed_{args.seed}' / f'fold_{fold}'
        log_dir = ROOT / 'logs' / f'seed_{args.seed}' / f'fold_{fold}'
        log_dir.mkdir(parents=True, exist_ok=True)
        teacher_ckpt = fold_root / 'teacher' / 'best.pt'
        for method in methods:
            out = fold_root / method
            if (out / 'test_metrics.json').is_file():
                print(f'SKIP fold={fold} {method} (complete)', flush=True)
                status['completed'] += 1
                status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
                continue
            if out.exists():
                raise RuntimeError(f'Incomplete output exists, remove it first: {out}')
            cmd = [sys.executable, '-u', str(CODE / 'train_four_class_vgg_all.py'), '--method', method, '--seed', str(args.seed), '--fold', str(fold), '--manifest', str(ROOT / 'splits' / f'fold_{fold}.json'), '--data-root', str(DATA_ROOT), '--output', str(ROOT), '--epochs', str(args.epochs), '--batch-size', str(args.batch_size), '--workers', '0', '--alpha', '0.5', '--temperature', '1.0', '--cache-npy', str(CACHE / 'cache_full_uint8.npy'), '--cache-index', str(CACHE / 'cache_full_index.json')]
            if method == 'teacher':
                cmd += ['--teacher-model', 'resnet101', '--label-noise', str(args.label_noise), '--noise-seed', str(args.noise_seed)]
            elif method == 'student':
                cmd += ['--student-model', 'resnet18']
            elif method == 'label':
                cmd += ['--student-model', 'resnet18', '--label-smoothing', '0.1']
            elif method == 'dkd':
                if not teacher_ckpt.is_file():
                    raise FileNotFoundError(f'Train the noisy teacher first: {teacher_ckpt}')
                cmd += ['--student-model', 'resnet18', '--teacher-kind', 'resnet101', '--teacher-checkpoint', str(teacher_ckpt), '--temperature', '1.0', '--tckd-weight', '1.0', '--nckd-weight', '2.0']
            elif method == 'takd':
                if not teacher_ckpt.is_file():
                    raise FileNotFoundError(f'Train the noisy teacher first: {teacher_ckpt}')
                cmd += ['--student-model', 'resnet18', '--assistant-model', 'resnet50', '--teacher-kind', 'resnet101', '--teacher-checkpoint', str(teacher_ckpt), '--alpha', '0.5', '--temperature', '1.0']
            else:
                if not teacher_ckpt.is_file():
                    raise FileNotFoundError(f'Train the noisy teacher first: {teacher_ckpt}')
                cmd += ['--student-model', 'resnet18', '--teacher-kind', 'resnet101', '--teacher-checkpoint', str(teacher_ckpt)]
            status['current'] = {'fold': fold, 'method': method}
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            print(f'START fold={fold} {method}', flush=True)
            t0 = time.time()
            with (log_dir / f'{method}.log').open('w', encoding='utf-8') as log:
                subprocess.run(cmd, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, check=True)
            status['completed'] += 1
            status.setdefault('elapsed_seconds', {})[f'fold{fold}/{method}'] = round(time.time() - t0, 1)
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            print(f'DONE fold={fold} {method} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    status.update(state='completed', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
if __name__ == '__main__':
    main()
