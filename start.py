"""Set up one public-source dataset in an external workspace. No GPU training."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
import urllib.error
import zipfile

ROOT = Path(__file__).resolve().parent
TASKS = ("Brain3", "Brain4", "MRI4x", "Breast10K", "KiTS19", "LiTS17", "OpenKBP_L1")
CHENG = ("Brain3", "MRI4x")
KAGGLE = {"Brain4": "masoudnickparvar/brain-tumor-mri-dataset",
          "Breast10K": "paultimothymooney/breast-histopathology-images"}


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_outside(p):
    require(p != ROOT and ROOT not in p.parents and p not in ROOT.parents,
            "Choose an external work directory.")


def digest(p, alg="sha256"):
    with p.open("rb") as f:
        return hashlib.file_digest(f, alg).hexdigest()


def get(url, dest, md5=None):
    require(url.startswith("https://"), "HTTPS required")
    if dest.exists() and (not md5 or digest(dest, "md5") == md5):
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_name(dest.name + ".partial")
    print("Downloading", dest.name, flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, 1024**2)
        expected = response.headers.get("Content-Length")
    require(tmp.stat().st_size and (not expected or int(expected) == tmp.stat().st_size),
            "Incomplete download")
    if md5:
        require(digest(tmp, "md5") == md5, "Figshare checksum mismatch")
    tmp.replace(dest)


def cheng(cache):
    folder = cache / "mat"
    folder.mkdir(exist_ok=True, parents=True)
    try:
        with urllib.request.urlopen("https://api.figshare.com/v2/articles/1512427", timeout=45) as r:
            files = json.load(r)["files"]
    except urllib.error.URLError as e:
        raise SystemExit("Figshare unavailable. Download the MAT files through the DOI in docs/README.md "
                         "and use --input DIR instead. " + str(e)) from e
    for item in files:
        if not item["name"].lower().endswith(".zip"):
            continue
        z = cache / (str(int(item["id"])) + ".zip")
        get(item["downloadUrl"] if "downloadUrl" in item else item["download_url"],
            z, item.get("computed_md5") or item.get("supplied_md5"))
        with zipfile.ZipFile(z) as src:
            for entry in src.infolist():
                name = Path(entry.filename).name
                if re.fullmatch(r"[0-9]+\.mat", name):
                    with src.open(entry) as a, (folder / name).open("wb") as b:
                        shutil.copyfileobj(a, b)
    require(all((folder/f"{i}.mat").is_file() for i in range(1,3065)),
            "Figshare returned incomplete data. See docs/README.md for manual import.")
    return folder


def official(task, cache):
    if task in CHENG:
        return cheng(cache / "Cheng")
    if task in KAGGLE:
        try:
            import kagglehub
        except ImportError as e:
            raise SystemExit("Install KaggleHub with python -m pip install -r tools/requirements-download.txt") from e
        root = Path(kagglehub.dataset_download(KAGGLE[task]))
        if task == "Brain4":
            return next(x.parent for x in root.rglob("Training") if (x.parent/"Testing").is_dir())
        candidates = [root/"IDC_regular_ps50_idx5", root]
        return next(x for x in candidates if x.is_dir() and len(
            [d for d in x.iterdir() if d.is_dir() and d.name.isdigit()]) == 279)
    if task == "LiTS17":
        raise ValueError("LiTS requires approval. Use --input with extracted training files. See docs/README.md.")
    repo = "neheller/kits19" if task == "KiTS19" else "ababier/open-kbp"
    dst = cache/task
    if not dst.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/"+repo+".git", str(dst)], check=True)
    require((dst/".git").is_dir(), "Incomplete source checkout")
    if task == "OpenKBP_L1":
        return dst/"provided-data"
    for i in range(210):
        case = f"case_{i:05d}"
        get("https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/"
            +case+".nii.gz", dst/"data"/case/"imaging.nii.gz")
    return dst/"data"


def crop(src, dest):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 45, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None, iterations=2)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    patch = image[y:y+height-1, x:x+width-1]
    ok, encoded = cv2.imencode(dest.suffix, cv2.resize(patch, (256, 256)))
    require(ok, "Could not encode image")
    encoded.tofile(dest)


def place(task, src, dst, cleaned):
    require(src.is_dir(), "Input directory missing")
    def copy(p, rel, transform=False):
        out = dst/rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if transform:
            crop(p, out)
        elif p.name.endswith(".nii.gz") and out.suffix == ".nii":
            with gzip.open(p, "rb") as a, out.open("xb") as b:
                shutil.copyfileobj(a, b)
        else:
            shutil.copyfile(p, out)
    if task in CHENG:
        for i in range(1, 3065):
            copy(src/f"{i}.mat", f"{i}.mat")
    elif task == "Brain4":
        for split in ("Training", "Testing"):
            for p in (src/split).glob("*/*"):
                if p.suffix.lower() in (".jpg", ".png", ".jpeg", ".bmp"):
                    copy(p, p.relative_to(src), not cleaned)
    elif task == "Breast10K":
        for folder in src.iterdir():
            if folder.is_dir() and folder.name.isdigit():
                for label in ("0", "1"):
                    for p in (folder/label).glob("*.png"):
                        copy(p, Path("dataset")/p.relative_to(src))
    elif task == "KiTS19":
        for i in range(210):
            for f in ("imaging.nii.gz", "segmentation.nii.gz"):
                rel = f"case_{i:05d}/{f}"
                copy(src/rel, rel)
    elif task == "LiTS17":
        for sub, kind in (("ct", "volume"), ("seg", "segmentation")):
            files = {}
            for p in src.rglob(kind+"-*.nii*"):
                key = p.name.removesuffix(".gz")
                require(key not in files, "Duplicate input volumes. Select only one training release.")
                files[key] = p
            for i in range(131):
                name = f"{kind}-{i}.nii"
                require(name in files, "LiTS requires all 131 training pairs, indices 0 to 130")
                copy(files[name], Path(sub)/name)
    else:
        for p in src.glob("*-pats/pt_*/*.csv"):
            copy(p, p.relative_to(src))


def unpack(folder, work, prefix):
    index = json.loads((folder/"index.json").read_text(encoding="utf8"))
    require(shutil.disk_usage(work).free > index["size"], "Insufficient disk space for inputs")
    seen = set()
    for name, size, checksum, count in index["parts"]:
        require(re.fullmatch(r"[A-Za-z0-9_]+-\d+\.zip", name), "Invalid archive name")
        path = folder/name
        require(path.stat().st_size == size and digest(path) == checksum, "Archive checksum mismatch")
        with zipfile.ZipFile(path) as z:
            require(len(z.infolist()) == count, "Unexpected file count")
            for info in z.infolist():
                target = (work/info.filename).resolve()
                require((work/prefix) in target.parents and target not in seen and
                        target.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".mat",".nii",".gz",".csv"},
                        "Unexpected archive entry")
                seen.add(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
    require(len(seen) == index["files"], "Incomplete bundle")


def validate(task, data):
    def valid(p):
        return p.is_file() and p.stat().st_size > 0
    if task in CHENG:
        require(all(valid(data/f"{i}.mat") for i in range(1,3065)), "Expected 3064 MAT files")
    if task == "KiTS19":
        for i in range(210):
            for name in ("imaging.nii.gz","segmentation.nii.gz"):
                with gzip.open(data/f"case_{i:05d}"/name) as f:
                    require(len(f.read(348))==348, "KiTS input is incomplete")
    if task == "LiTS17":
        require(all(valid(data/f"{kind}-{i}.nii") for i in range(131)
                    for kind in ("ct/volume","seg/segmentation")), "Expected 131 LiTS pairs")
    if task == "OpenKBP_L1":
        seen=set()
        for split,n in (("train",200),("validation",40),("test",100)):
            paths=list((data/(split+"-pats")).glob("pt_*"))
            ids={int(p.name[3:]) for p in paths}
            require(len(paths)==len(ids)==n and not seen.intersection(ids), "Incorrect OpenKBP partition")
            seen.update(ids)
            require(all(valid(p/(k+".csv")) for p in paths for k in
                        ("ct","dose","possible_dose_mask","voxel_dimensions")), "Missing OpenKBP files")
    if task not in ("OpenKBP_L1", "MRI4x"):
        from tools.generate_folds import generate, signature
        require(signature(task,generate(task,data))==json.loads((ROOT/"tools/fold_signatures.json").read_text())[task],
                "Fold membership, labels or ordering differ from archive")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS+("check",), nargs="?", default="check")
    src=p.add_mutually_exclusive_group()
    src.add_argument("--official",action="store_true",help="Get the upstream dataset")
    src.add_argument("--input",type=Path,help="Extracted upstream input directory")
    src.add_argument("--bundles",type=Path,help="Local directory with index.json and ZIP parts")
    p.add_argument("--cleaned",action="store_true",help="Brain4 input has already been cropped")
    p.add_argument("--work",type=Path,help="New workspace outside the checkout")
    p.add_argument("--prepare",action="store_true",help="Also run formal preprocessing")
    args=p.parse_args()
    task=args.task
    if task=="check":
        run("tools/verify_formal.py")
        run("tools/smoke_test.py")
        return
    if args.cleaned and not (args.input and task=="Brain4"):
        p.error("--cleaned requires Brain4 --input")
    work=(args.work or ROOT.parent/"CTKD-work"/task).resolve()
    check_outside(work)
    if work.exists():
        p.error("Workspace already exists. Use workflow.py for later stages or give a fresh --work path.")
    folder=(args.bundles or ROOT/"experiments"/task/"bundles").resolve()
    if task=="MRI4x" and not args.bundles and not (folder/"index.json").is_file():
        folder=ROOT/"experiments/Brain3"/"bundles"
    prefix="provided-data" if task=="OpenKBP_L1" else "data"
    source=args.input.resolve() if args.input else None
    if args.official:
        cache=(work.parent/"CTKD-downloads").resolve()
        check_outside(cache)
        source=official(task,cache)
    if source:
        require(source.is_dir() and source not in work.parents, "Use a separate extracted input directory")
    elif not (folder/"index.json").is_file():
        p.error("Use --official, --input DIR or --bundles DIR. See docs/README.md.")
    run("workflow.py", task, "init", "--work",work,"--execute")
    if source:
        place(task,source,work/prefix,args.cleaned)
    else:
        unpack(folder,work,prefix)
    validate(task,work/prefix)
    print("Input checks passed.",flush=True)
    if args.prepare:
        run("workflow.py",task,"prepare","--work",work,"--execute")
    for stage in (["train"] if args.prepare else ["prepare","train"]):
        print(f'python workflow.py {task} {stage} --work "{work}" --execute')
    if task in ("OpenKBP_L1","KiTS19","LiTS17"):
        print(f'python workflow.py {task} test --work "{work}" --execute')


if __name__=="__main__":
    main()
