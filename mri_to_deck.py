#!/usr/bin/env python3
"""
mri_to_deck.py - turn public knee MRI datasets into decks for Ortho Film Room.

Run on your own computer, after downloading the dataset (it needs no internet
otherwise, apart from fetching the fastMRI+ label files the first time).

  pip install numpy pillow h5py

  # fastMRI knee + fastMRI+ expert boxes ("find the lesion" cards)
  python mri_to_deck.py fastmri --data /path/to/knee_multicoil_train /path/to/knee_multicoil_val --out decks

  # MRNet ("ACL tear? meniscal tear? other?" cards, 3 planes)
  python mri_to_deck.py mrnet --data /path/to/MRNet-v1.0 --out decks

Options:
  --limit N      studies to include (default 300; 0 = all)
  --part-mb MB   start a new zip when a part reaches this size (default 250)
  --seed S       random seed for which studies are picked (default 7)

Each zip it writes can be dropped into the app's "MRI decks" box. Drop all the
parts of a deck together, or one at a time; they merge into one deck.
"""
import argparse, csv, glob, io, json, os, random, sys, urllib.request, zipfile
from collections import defaultdict

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.exit("Needs numpy and Pillow:  pip install numpy pillow h5py")

FASTMRI_PLUS = "https://raw.githubusercontent.com/microsoft/fastmri-plus/main/Annotations/"


def to_jpeg(arr2d, lo, hi, quality=88):
    a = np.clip((arr2d.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    b = io.BytesIO()
    Image.fromarray((a * 255).astype(np.uint8)).save(b, "JPEG", quality=quality)
    return b.getvalue()


def window(vol):
    v = vol[np.isfinite(vol)]
    return float(np.percentile(v, 0.5)), float(np.percentile(v, 99.7))


class DeckWriter:
    """Writes studies into one or more zip parts, each with its own deck.json."""

    def __init__(self, out, slug, meta, part_mb):
        os.makedirs(out, exist_ok=True)
        self.out, self.slug, self.meta, self.limit = out, slug, meta, part_mb * 2**20
        self.part, self.zip, self.studies, self.size, self.paths = 0, None, [], 0, []

    def _open(self):
        self.part += 1
        path = os.path.join(self.out, f"{self.slug}-part{self.part}.zip")
        self.zip = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED)
        self.paths.append(path)
        self.studies, self.size = [], 0

    def _close(self):
        if self.zip:
            self.zip.writestr("deck.json", json.dumps(dict(self.meta, format="ofr-mr-1", studies=self.studies)))
            self.zip.close()
            self.zip = None

    def add(self, study, series_images):
        """study: dict without slice paths; series_images: list of (name, [jpeg bytes], w, h)."""
        if self.zip is None or self.size > self.limit:
            self._close()
            self._open()
        series = []
        for si, (name, jpgs, w, h) in enumerate(series_images):
            paths = []
            for i, data in enumerate(jpgs):
                p = f"{study['id']}/s{si}_{i:03d}.jpg"
                self.zip.writestr(p, data)
                self.size += len(data)
                paths.append(p)
            series.append({"name": name, "w": w, "h": h, "slices": paths})
        self.studies.append(dict(study, series=series))

    def finish(self):
        self._close()
        return self.paths


def fetch_labels(path, name):
    local = os.path.join(path, name) if path else None
    if local and os.path.exists(local):
        return open(local, newline="").read()
    print(f"Fetching {name} from the fastMRI+ GitHub repo...")
    with urllib.request.urlopen(FASTMRI_PLUS + name, timeout=60) as r:
        return r.read().decode()


def run_fastmri(a):
    try:
        import h5py
    except ImportError:
        sys.exit("fastMRI files need h5py:  pip install h5py")
    reviewed = {r[0].strip() for r in csv.reader(io.StringIO(fetch_labels(a.labels, "knee_file_list.csv"))) if r and r[0].strip()}
    boxes = defaultdict(list)
    for r in csv.DictReader(io.StringIO(fetch_labels(a.labels, "knee.csv"))):
        boxes[r["file"].strip()].append(r)
    files = {}
    for d in a.data:
        for p in glob.glob(os.path.join(d, "**", "*.h5"), recursive=True):
            stem = os.path.splitext(os.path.basename(p))[0]
            if stem in reviewed:
                files[stem] = p
    if not files:
        sys.exit("No fastMRI knee .h5 files from the fastMRI+ reviewed list were found under --data.")
    stems = sorted(files)
    random.Random(a.seed).shuffle(stems)
    # keep roughly the dataset's own mix of normal and abnormal studies
    if a.limit:
        stems = stems[: a.limit]
    w = DeckWriter(a.out, "fastmri-knee", {"deck": "fastMRI+ knee (coronal)", "task": "find",
                   "credit": "fastMRI (NYU Langone) with fastMRI+ annotations (Zhao et al., Sci Data 2022). Academic use under the fastMRI data sharing agreement."}, a.part_mb)
    done = skipped = 0
    for stem in stems:
        try:
            with h5py.File(files[stem], "r") as f:
                key = "reconstruction_rss" if "reconstruction_rss" in f else "reconstruction_esc" if "reconstruction_esc" in f else None
                if key is None:
                    skipped += 1  # test-set files have no reference images
                    continue
                vol = f[key][:][:, ::-1, :]  # fastMRI+ boxes were drawn on up/down flipped images
                acq = f.attrs.get("acquisition", "")
        except OSError as e:
            print(f"  skipping {stem}: {e}")
            skipped += 1
            continue
        acq = acq.decode() if isinstance(acq, bytes) else str(acq)
        name = "Coronal PD fat-sat" if "PDFS" in acq else "Coronal PD" if acq else "Coronal"
        lo, hi = window(vol)
        jpgs = [to_jpeg(s, lo, hi) for s in vol]
        bx, study_labels = [], set()
        for r in boxes.get(stem, []):
            label = r["label"].strip()
            if label.lower() == "artifact":
                continue
            study_labels.add(label)
            if r.get("x", "").strip() and r.get("width", "").strip():
                bx.append({"s": 0, "i": int(r["slice"]), "x": float(r["x"]), "y": float(r["y"]),
                           "w": float(r["width"]), "h": float(r["height"]), "l": label})
        w.add({"id": "fastmri-" + stem, "labels": sorted(study_labels), "boxes": bx}, [(name, jpgs, vol.shape[2], vol.shape[1])])
        done += 1
        if done % 25 == 0:
            print(f"  {done} studies converted")
    paths = w.finish()
    print(f"Done: {done} studies in {len(paths)} zip(s){f', {skipped} skipped' if skipped else ''}:")
    for p in paths:
        print("  " + p)


def read_mrnet_labels(root, split, task):
    p = os.path.join(root, f"{split}-{task}.csv")
    if not os.path.exists(p):
        return {}
    return {r[0].zfill(4): r[1].strip() in ("1", "1.0") for r in csv.reader(open(p)) if len(r) >= 2}


def run_mrnet(a):
    root = a.data[0]
    if not os.path.isdir(os.path.join(root, "train")) and os.path.isdir(os.path.join(root, "MRNet-v1.0")):
        root = os.path.join(root, "MRNet-v1.0")
    items = []
    for split in ("train", "valid"):
        lab = {t: read_mrnet_labels(root, split, t) for t in ("abnormal", "acl", "meniscus")}
        for p in sorted(glob.glob(os.path.join(root, split, "sagittal", "*.npy"))):
            sid = os.path.splitext(os.path.basename(p))[0].zfill(4)
            if sid in lab["abnormal"]:
                items.append((split, sid, lab["abnormal"][sid], lab["acl"].get(sid, False), lab["meniscus"].get(sid, False)))
    if not items:
        sys.exit("No MRNet exams found. Point --data at the folder containing train/, valid/ and the label csvs.")
    rng = random.Random(a.seed)
    rng.shuffle(items)
    if a.limit and a.limit < len(items):
        # stratify so every combination of findings is represented
        groups = defaultdict(list)
        for it in items:
            groups[it[2:]].append(it)
        picked = []
        while len(picked) < a.limit:
            for g in groups.values():
                if g and len(picked) < a.limit:
                    picked.append(g.pop())
        items = picked
        rng.shuffle(items)
    w = DeckWriter(a.out, "mrnet-knee", {"deck": "MRNet knee", "task": "labels",
                   "options": ["ACL tear", "Meniscal tear", "Other abnormality"],
                   "credit": "MRNet, Stanford AIMI (Bien et al., PLOS Medicine 2018). Research use under Stanford's terms."}, a.part_mb)
    for n, (split, sid, abn, acl, men) in enumerate(items, 1):
        series = []
        for plane in ("sagittal", "coronal", "axial"):
            p = os.path.join(root, split, plane, sid + ".npy")
            if not os.path.exists(p):
                continue
            vol = np.load(p)
            lo, hi = window(vol)
            series.append((plane.capitalize(), [to_jpeg(s, lo, hi) for s in vol], vol.shape[2], vol.shape[1]))
        labels = (["ACL tear"] if acl else []) + (["Meniscal tear"] if men else []) + (["Other abnormality"] if abn and not (acl or men) else [])
        w.add({"id": f"mrnet-{split}-{sid}", "labels": labels, "abnormal": bool(abn), "boxes": []}, series)
        if n % 25 == 0:
            print(f"  {n} exams converted")
    paths = w.finish()
    print(f"Done: {len(items)} exams in {len(paths)} zip(s):")
    for p in paths:
        print("  " + p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["fastmri", "mrnet"])
    ap.add_argument("--data", nargs="+", required=True, help="dataset folder(s)")
    ap.add_argument("--out", default="decks")
    ap.add_argument("--labels", help="folder holding fastMRI+ knee.csv and knee_file_list.csv (fetched from GitHub if omitted)")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--part-mb", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    (run_fastmri if a.dataset == "fastmri" else run_mrnet)(a)


if __name__ == "__main__":
    main()
