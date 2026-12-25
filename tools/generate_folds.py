"""Recover the formal folds from data in a private working directory."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

NAMES = ("train", "valid", "test")


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def three(root):
    import h5py

    records = defaultdict(list)
    for p in sorted(root.glob("*.mat"), key=lambda p: int(p.stem)):
        with h5py.File(p) as h:
            if h["cjdata/image"].shape != (512, 512):
                continue
            label = int(np.asarray(h["cjdata/label"][()]).squeeze()) - 1
            pid = "".join(
                chr(int(x)) for x in np.asarray(h["cjdata/PID"][()]).flat
            ).strip()
            if not pid or label not in (0, 1, 2):
                raise ValueError("Invalid patient metadata")
            records[pid].append([p.name, label])
    ids = sorted(records)
    if len(ids) != 232:
        raise ValueError("Expected 232 patients after filtering")
    for i, (pool, test) in enumerate(
        KFold(3, shuffle=True, random_state=42).split(ids), 1
    ):
        tr, va = train_test_split(
            [ids[j] for j in pool], test_size=0.2, random_state=42 + i
        )
        groups = dict(zip(NAMES, [tr, va, [ids[j] for j in test]]))
        parts = {
            k: sorted(
                (row for pid in group for row in records[pid]),
                key=lambda row: int(Path(row[0]).stem),
            )
            for k, group in groups.items()
        }
        yield dict(
            fold=i, patient_ids=groups, splits=parts, protocol="patient_grouped_3fold"
        )


def four(root):
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    rows = sorted(
        [
            [p.relative_to(root).as_posix(), y]
            for y, name in enumerate(classes)
            for part in ("Training", "Testing")
            for p in (root / part / name).iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )
    if len(rows) != 7023:
        raise ValueError("Expected 7023 images")
    labels = np.array([y for _, y in rows])
    folds = StratifiedKFold(3, shuffle=True, random_state=42)
    for i, (pool, test) in enumerate(folds.split(np.zeros(len(rows)), labels), 1):
        tr, va = train_test_split(
            pool, test_size=0.2, random_state=42 + i, stratify=labels[pool]
        )
        parts = {k: [rows[j] for j in ids] for k, ids in zip(NAMES, (tr, va, test))}
        yield dict(
            fold=i,
            splits=parts,
            class_names=classes,
            protocol="all_data_image_level_stratified_3fold",
        )


def breast(root):
    folders = sorted(
        (p for p in (root / "dataset").iterdir() if p.is_dir()), key=lambda p: p.name
    )
    if len(folders) != 279:
        raise ValueError("Expected 279 patient directories")
    chosen = sorted(random.Random(20261130).sample(folders, 100), key=lambda p: p.name)
    records = [
        [
            [
                (p.relative_to(root).as_posix(), label)
                for p in sorted(
                    (folder / str(label)).glob("*.png"), key=lambda p: p.name
                )
            ]
            for label in (0, 1)
        ]
        for folder in chosen
    ]
    # The stream continues across groups and folds. Do not reseed per patient.
    rng = random.Random(20261205)
    folds = {}
    for i, (pool, test) in enumerate(
        KFold(3, shuffle=True, random_state=42).split(chosen), 1
    ):
        train, val = train_test_split(pool, test_size=0.2, random_state=42 + i)
        manifest = {}
        for name, indices in zip(("train", "val", "test"), (train, val, test)):
            rows = []
            for j in indices:
                neg, pos = records[j]
                n = len(neg) + len(pos)
                if n <= 100:
                    rows.extend(neg + pos)
                else:
                    a = min(len(pos), round(100 * len(pos) / n))
                    b = min(len(neg), 100 - a)
                    a = min(len(pos), 100 - b)
                    rows.extend(rng.sample(pos, a) + rng.sample(neg, b))
            rows.sort()
            manifest[name + "_paths"] = [p for p, _ in rows]
            manifest[name + "_labels"] = [y for _, y in rows]
        folds[f"fold_{i}.json"] = manifest
    return folds


def generate(task, root):
    if task == "Breast10K":
        return breast(root)
    if task == "KiTS19":
        rng = np.random.default_rng(42)
        ids = rng.permutation([f"case_{j:05d}" for j in range(210)])
        folds, tests = [], []
        for i in range(3):
            pool = rng.permutation(np.concatenate((ids[: 70 * i], ids[70 * (i + 1) :])))
            folds.append(dict(train=sorted(pool[21:]), val=sorted(pool[:21])))
            tests.append(sorted(ids[70 * i : 70 * (i + 1)]))
        return {"splits_final.json": folds, "external_test_cases.json": tests}
    if task == "LiTS17":
        result = {}
        for i, (pool, test) in enumerate(
            KFold(3, shuffle=True, random_state=42).split(range(131))
        ):
            tr, va = train_test_split(pool, test_size=0.2, random_state=42 + i)
            parts = [group.tolist() for group in (tr, va, test)]
            result[f"split_lock_s42_f{i}.json"] = dict(
                fold=i,
                seed_used_for_split=42,
                split_sha256=fingerprint(parts),
                train=parts[0],
                val=parts[1],
                test=parts[2],
                counts=dict(zip(("train", "val", "test"), map(len, parts))),
            )
        return result
    result = {}
    for m in three(root) if task == "Brain3" else four(root):
        paths = [
            str((root / rel).resolve()) for k in NAMES for rel, _ in m["splits"][k]
        ]
        m["split_sha256"] = hashlib.sha256("\n".join(paths).encode()).hexdigest()
        result[f"fold_{m['fold']}.json"] = m
    return result


def signature(task, data):
    if task.startswith("Brain"):
        data = {k: v["splits"] for k, v in data.items()}
    if task == "LiTS17":
        data = {
            k: [v[name] for name in ("train", "val", "test")] for k, v in data.items()
        }
    return fingerprint(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", choices=["Brain3", "Brain4", "Breast10K", "KiTS19", "LiTS17"]
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = generate(args.task, args.data.resolve())
    expected = json.loads(Path(__file__).with_name("fold_signatures.json").read_text())
    if signature(args.task, data) != expected[args.task]:
        raise ValueError(
            "Generated fold membership, order or labels differ from the formal cohort"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for name in data:
        if (args.out / name).exists():
            raise FileExistsError(args.out / name)
    for name, content in data.items():
        with (args.out / name).open("x", encoding="utf-8", newline="\n") as f:
            json.dump(content, f, indent=1 if args.task == "Breast10K" else 2)
    print(args.task, "all 3 folds match the archived membership and order")
