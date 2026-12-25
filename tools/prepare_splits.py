"""Verify archived splits. Optional --out creates a private local staging directory."""
import argparse
import json
from pathlib import Path, PureWindowsPath
import tarfile
import zipfile


def load(task, src):
    names = [f'fold_{i}.json' for i in range(1, 4)]
    if task == 'Brain3':
        with tarfile.open(src) as t:
            return {n: t.extractfile('three_class_full_cv3x3_20261206/splits/'+n).read() for n in names}
    if task in ('Brain4', 'KiTS19'):
        if task == 'KiTS19':
            names = ['splits_final.json', 'external_test_cases.json']
        return {n: (src/n).read_bytes() for n in names}
    with zipfile.ZipFile(src) as z:
        if task == 'LiTS17':
            names = [f'split_lock_s42_f{i}.json' for i in range(3)]
        elif task == 'PTV':
            names = ['splits_final.json', 'nnunet_outer_test_folds.json']
        elif task == 'ClinicalDose':
            names = ['splits_nested10.json']
        data = {}
        for n in names:
            x, = [x for x in z.namelist() if x.endswith('/'+n)]
            data[n] = z.read(x)
        return data


def verify(task, data):
    j = {k: json.loads(v) for k, v in data.items()}
    groups = []
    for i in range(3):
        if task == 'LiTS17':
            r = j[f'split_lock_s42_f{i}.json']
            if r['fold'] != i or r['seed_used_for_split'] != 42:
                raise ValueError('Unexpected LiTS split')
            parts = r['train'], r['val'], r['test']
        elif task in ('KiTS19', 'PTV'):
            r = j['splits_final.json'][i]
            test = (j['external_test_cases.json'][i] if task == 'KiTS19'
                    else j['nnunet_outer_test_folds.json'][i]['test'])
            parts = r['train'], r['val'], test
        elif task == 'ClinicalDose':
            r = list(j['splits_nested10.json']['folds'].values())[i]
            parts = r['train'], r['validation'], r['outer_test']
        else:
            r = j[f'fold_{i+1}.json']
            keys = ('train','valid','test')
            if task == 'Brain3':
                parts = [r['patient_ids'][key] for key in keys]
            elif task == 'Brain4':
                parts = [[row[0] for row in r['splits'][key]] for key in keys]
            else:
                parts = [r[key+'_paths'] for key in ('train','val','test')]
                if any(len(v) != len(set(v)) for v in parts):
                    raise ValueError('Duplicate patch')
                # Each fold independently samples patches within the same patients.
                parts = [{PureWindowsPath(x).parts[-3] for x in v} for v in parts]
        sets = list(map(set, parts))
        if len(set.union(*sets)) != sum(map(len, parts)):
            raise ValueError('Duplicate or overlapping split members')
        groups.append(sets)
    tests = [g[2] for g in groups]
    cohort = set.union(*tests)
    if len(cohort) != sum(map(len, tests)) or any(set.union(*g) != cohort for g in groups):
        raise ValueError('Test folds overlap or do not cover cohort')
    return [list(map(len, g)) for g in groups]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['Brain3','Brain4','Breast10K','PTV','KiTS19','ClinicalDose','LiTS17'])
    p.add_argument('source', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    data = load(a.task, a.source)
    print(a.task, verify(a.task, data))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        for name, blob in data.items():
            with (a.out/name).open('xb') as f:
                f.write(blob)
