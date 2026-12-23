"""Create nested 3-fold splits for nnU-Net: inner train/val plus untouched outer test."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw-dataset', type=Path,
                   default=Path(r'nnUNet_raw/Dataset501_PTV78'))
    p.add_argument('--preprocessed-dataset', type=Path,
                   default=Path(r'nnUNet_preprocessed/Dataset501_PTV78'))
    p.add_argument('--test-manifest', type=Path,
                   default=Path(r'data/nnunet_outer_test_folds.json'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--inner-val-size', type=int, default=10)
    a = p.parse_args()

    ids = sorted(x.name.removesuffix('_0000.nii.gz')
                 for x in (a.raw_dataset / 'imagesTr').glob('*_0000.nii.gz'))
    if len(ids) != 78 or len(set(ids)) != 78:
        raise ValueError(f'Expected 78 unique cases, found {len(ids)}')
    fold_indices = np.array_split(np.random.RandomState(a.seed).permutation(len(ids)), 3)
    all_idx = set(range(len(ids)))
    nnunet_splits, tests = [], []
    for fold, outer_test_idx in enumerate(fold_indices):
        outer_test_idx = set(map(int, outer_test_idx))
        outer_train_idx = sorted(all_idx - outer_test_idx)
        outer_train_ids = [ids[i] for i in outer_train_idx]
        test_ids = [ids[i] for i in sorted(outer_test_idx)]
        inner_train, inner_val = train_test_split(
            outer_train_ids, test_size=a.inner_val_size, random_state=a.seed + fold,
            shuffle=True)
        nnunet_splits.append({'train': sorted(inner_train), 'val': sorted(inner_val)})
        tests.append({'fold': fold, 'test': test_ids,
                      'outer_train': sorted(outer_train_ids)})
        print(f'fold {fold}: inner train={len(inner_train)}, inner val={len(inner_val)}, '
              f'untouched test={len(test_ids)}')

    a.preprocessed_dataset.mkdir(parents=True, exist_ok=True)
    (a.preprocessed_dataset / 'splits_final.json').write_text(
        json.dumps(nnunet_splits, indent=2), encoding='utf-8')
    a.test_manifest.parent.mkdir(parents=True, exist_ok=True)
    a.test_manifest.write_text(json.dumps(tests, indent=2), encoding='utf-8')
    print(f'nnU-Net split file: {a.preprocessed_dataset / "splits_final.json"}')
    print(f'Outer-test manifest: {a.test_manifest}')


if __name__ == '__main__':
    main()
