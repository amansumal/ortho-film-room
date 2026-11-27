#!/usr/bin/env python3
"""
build_fracatlas_site.py - put FracAtlas fracture images into your Ortho Film Room
GitHub repository, so the app loads them from the site with no import step.

  pip install pillow
  python build_fracatlas_site.py ~/Downloads/FracAtlas.zip ~/Documents/ortho-film-room

The first argument is the FracAtlas zip from Figshare (or the folder you unzipped
it to). The second is your repository folder. It writes a "fracatlas" folder there
holding resized images, deck.json (labels and fracture outlines) and a README
with the CC BY 2.5 credit the licence requires.

Options:
  --normals R   normal films per fractured film: 0, 0.5, 1 (default), 2, or "all"
  --max-side N  shrink images whose longest side is bigger than N pixels (default 1600)
  --quality Q   JPEG quality (default 85)
  --seed S      which normal films get picked (default 7)
"""
import argparse, csv, io, json, os, random, shutil, sys, zipfile

try:
    from PIL import Image, ImageFile
except ImportError:
    sys.exit("Needs Pillow:  pip install pillow")
ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few FracAtlas JPEGs are missing their last bytes

REGIONS = ["hand", "leg", "hip", "shoulder", "mixed"]
VIEWS = ["frontal", "lateral", "oblique"]
CREDIT = ("FracAtlas (Abedeen et al., Scientific Data 2023, doi:10.1038/s41597-023-02432-4), "
          "CC BY 2.5. Images resized for the web.")


class Source:
    """Reads files from the zip or from an unzipped folder by name."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None
        if self.zip:
            self.names = [n for n in self.zip.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        elif os.path.isdir(path):
            self.names = [os.path.relpath(os.path.join(d, f), path).replace(os.sep, "/") for d, _, fs in os.walk(path) for f in fs]
            self.root = path
        else:
            sys.exit(f"{path} is not a zip file or a folder.")

    def find(self, test):
        return [n for n in self.names if test(n)]

    def read(self, name):
        if self.zip:
            return self.zip.read(name)
        with open(os.path.join(self.root, name), "rb") as f:
            return f.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="FracAtlas zip or unzipped folder")
    ap.add_argument("repo", help="your ortho-film-room repository folder")
    ap.add_argument("--normals", default="1")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if not os.path.exists(os.path.join(a.repo, "index.html")):
        sys.exit(f"{a.repo} has no index.html. Point the second argument at your ortho-film-room repository folder.")
    if not os.path.isdir(os.path.join(a.repo, ".git")):
        sys.exit(f"{a.repo} is not a git repository. Run this inside the ortho-film-room folder you cloned from GitHub.")
    src = Source(os.path.expanduser(a.source))
    csvs = src.find(lambda n: n.lower().endswith("dataset.csv"))
    if not csvs:
        sys.exit("No dataset.csv found. Is this the FracAtlas download from Figshare?")
    rows = list(csv.DictReader(io.StringIO(src.read(csvs[0]).decode("utf-8-sig"))))
    images = {os.path.basename(n): n for n in src.find(lambda n: "/images/" in "/" + n.lower() and n.lower().endswith((".jpg", ".jpeg", ".png")))}

    ann = {}
    cocos = src.find(lambda n: "coco" in n.lower() and n.lower().endswith(".json"))
    if cocos:
        coco = json.loads(src.read(cocos[0]))
        by_id = {i["id"]: i["file_name"] for i in coco["images"]}
        for x in coco["annotations"]:
            fn = by_id.get(x["image_id"])
            if not fn:
                continue
            e = ann.setdefault(fn, {"b": [], "p": []})
            if x.get("bbox"):
                e["b"].append([float(v) for v in x["bbox"]])
            for s in x.get("segmentation") or []:
                if isinstance(s, list) and len(s) >= 6:
                    e["p"].append([float(v) for v in s])
    else:
        print("Warning: no COCO annotation file found, so fractures will have no outlines.")

    flag = lambda r, k: str(r.get(k, "")).strip() in ("1", "1.0")
    rows = [r for r in rows if r.get("image_id") in images]
    fx = [r for r in rows if flag(r, "fractured")]
    nm = [r for r in rows if not flag(r, "fractured")]
    random.Random(a.seed).shuffle(nm)
    n_norm = len(nm) if a.normals == "all" else round(len(fx) * float(a.normals))
    pick = fx + nm[:n_norm]
    if not pick:
        sys.exit("Found dataset.csv but none of its images.")

    out = os.path.join(a.repo, "fracatlas")
    img_dir = os.path.join(out, "img")
    if os.path.isdir(img_dir):
        shutil.rmtree(img_dir)
    os.makedirs(img_dir)

    cards, total, skipped = [], 0, []
    for i, r in enumerate(pick, 1):
        name = r["image_id"]
        out_name = os.path.splitext(name)[0] + ".jpg"
        path = os.path.join(img_dir, out_name)
        try:
            im = Image.open(io.BytesIO(src.read(images[name])))
            im = im.convert("L") if im.mode not in ("L", "RGB") else im
            scale = min(1.0, a.max_side / max(im.size))
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            im.save(path, "JPEG", quality=a.quality, optimize=True)
        except Exception as err:
            print(f"  skipping {name}: {err}")
            skipped.append(name)
            continue
        total += os.path.getsize(path)
        e = ann.get(name, {"b": [], "p": []})
        card = {"f": out_name, "id": name, "fx": int(flag(r, "fractured")),
                "r": [k for k in REGIONS if flag(r, k)], "v": [k for k in VIEWS if flag(r, k)]}
        if flag(r, "fractured"):
            card["n"] = int(float(r.get("fracture_count") or 0))
        if flag(r, "hardware"):
            card["hw"] = 1
        if flag(r, "multiscan"):
            card["ms"] = 1
        if e["b"]:
            card["b"] = [[round(v * scale, 1) for v in b] for b in e["b"]]
        if e["p"]:
            card["p"] = [[round(v * scale) for v in p] for p in e["p"]]
        cards.append(card)
        if i % 200 == 0:
            print(f"  {i} of {len(pick)} images")

    with open(os.path.join(out, "deck.json"), "w") as f:
        json.dump({"format": "ofr-fa-1", "credit": CREDIT, "cards": cards}, f, separators=(",", ":"))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("# FracAtlas images\n\n"
                "These radiographs and fracture annotations are from FracAtlas: Abedeen I, et al. "
                "*FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of "
                "Musculoskeletal Radiographs.* Scientific Data 10, 521 (2023). "
                "https://doi.org/10.1038/s41597-023-02432-4\n\n"
                "Original dataset: https://figshare.com/articles/dataset/The_dataset/22363012\n\n"
                "Licence: Creative Commons Attribution 2.5 (https://creativecommons.org/licenses/by/2.5/). "
                f"Changes: a subset of {len(cards)} images, resized to at most {a.max_side} px and "
                "re-encoded as JPEG; annotations rescaled to match.\n")
    n_fx = sum(c["fx"] for c in cards)
    print(f"Done: {len(cards)} images ({n_fx} fractured, {len(cards) - n_fx} normal), "
          f"{total / 2**20:.0f} MB, in {out}" + (f"; skipped {len(skipped)} unreadable" if skipped else ""))
    if total > 900 * 2**20:
        print("Warning: GitHub Pages sites are limited to 1 GB. Use --normals 0.5 or --max-side 1200 to shrink it.")


if __name__ == "__main__":
    main()
