#!/usr/bin/env python3
"""
data_preprocessing.py — Convert TrashCan 1.0 (COCO instance) -> YOLO detection format
with a VIDEO train/val/test split.

Why video-disjoint: TrashCan frames are named `vid_XXXXXX_frameYYYYYYY.jpg` from dataset of Kaggle.
The dataset's official train/val split balances class counts, so near-identical
frames from the same video land in both splits -> data leakage -> inflated mAP.
We pool all images and assign WHOLE videos to each split, so no video is shared.

Outputs (under --out):
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt      # YOLO: "<cls> <cx> <cy> <w> <h>" normalized
  data.yaml                          # ultralytics config (val -> val; test held out)
  classes.txt
  split_manifest.json                # which video IDs went to which split (reproducible)
  leakage_report.txt                 # proof the official split shared videos

Usage (Kaggle):
  python data_preprocessing.py \
    --root /kaggle/input/trashcan-1-0 \
    --out  /kaggle/working/trashcan_yolo
"""
import argparse, json, os, re, random, shutil
from collections import defaultdict
from pathlib import Path

VID_RE = re.compile(r"(vid_\d+)")  # video id embedded in the file name


def find_root(root: Path) -> Path:
    # Get the project root (TrashCan_Agent)
    project_root = Path(__file__).resolve().parent.parent

    # Dataset directory
    root = project_root / "dataset" / "material_version"

    if list(root.glob("instances_*_trashcan.json")):
        return root
    
    raise FileNotFoundError(
        f"Could not find instances_*_trashcan.json under {root}"
    )


def load_coco(json_path: Path, img_dir: Path):
    """Return (images, anns_by_img, categories) for one COCO file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = {}

    for image in data["images"]:
        images[image["id"]] = image

    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)

    # attach source folder so we can locate the jpg later
    for im in images.values():
        im["_src"] = img_dir / im["file_name"]
    return images, anns, data["categories"]


def video_of(file_name: str) -> str:
    m = VID_RE.search(file_name)
    return m.group(1) if m else file_name  # fallback: treat file as its own "video"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root (holds train/ val/ and JSONs)")
    ap.add_argument("--out", required=True, help="output dir for YOLO dataset")
    ap.add_argument("--ratios", default="0.70,0.15,0.15", help="train,val,test by VIDEO")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    args = ap.parse_args()

    root = find_root(Path(args.root))
    out = Path(args.out)
    r_train, r_val, r_test = (float(x) for x in args.ratios.split(","))
    assert abs(r_train + r_val + r_test - 1.0) < 1e-6, "ratios must sum to 1"

    # --- load both official splits (Kaggle dataset re-split from scratch) ---
    train_imgs, train_anns, cats = load_coco(
        root / "instances_train_trashcan.json", root / "train")
    val_imgs, val_anns, _ = load_coco(
        root / "instances_val_trashcan.json", root / "val")

    # category_id by sorted id
    cat_ids = sorted(c["id"] for c in cats)
    id2idx = {cid: i for i, cid in enumerate(cat_ids)}
    names = [next(c["name"] for c in cats if c["id"] == cid) for cid in cat_ids]
    print(f"{len(names)} classes: {names}")

    # --- pool everything, keyed by image, remember which official split it came from ---
    pool = {}  # key -> dict(img, anns, official)
    for official, (imgs, anns) in [("train", (train_imgs, train_anns)),
                                   ("val", (val_imgs, val_anns))]:
        for iid, im in imgs.items():
            key = f"{official}:{iid}"
            pool[key] = {"img": im, "anns": anns.get(iid, []), "official": official}

    # --- group image keys by video id ---
    vid2keys = defaultdict(list)
    for key, rec in pool.items():
        vid2keys[video_of(rec["img"]["file_name"])].append(key)

    
    off_train_vids, off_val_vids = set(), set()
    for key, rec in pool.items():
        v = video_of(rec["img"]["file_name"])
        (off_train_vids if rec["official"] == "train" else off_val_vids).add(v)
    shared = off_train_vids & off_val_vids

    # --- assign WHOLE videos to train/val/test (deterministic) ---
    vids = sorted(vid2keys)
    random.Random(args.seed).shuffle(vids)
    n = len(vids)
    n_tr = int(n * r_train)
    n_val = int(n * r_val)
    n_test = int(n * r_test)
    assign = {}
    for i, v in enumerate(vids):
        assign[v] = "train" if i < n_tr else ("val" if i < n_tr + n_val else "test")

    # --- make dirs ---
    for sp in ("train", "val", "test"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # --- write images + YLOO labels ---
    counts = defaultdict(int)
    for v, keys in vid2keys.items():
        sp = assign[v]
        for key in keys:
            rec = pool[key]
            im = rec["img"]
            W, H = im["width"], im["height"]
            # unique stem (official prefix avoids train/val id collisions)
            stem = f'{rec["official"]}_{Path(im["file_name"]).stem}'
            src = im["_src"]
            dst_img = out / "images" / sp / (stem + ".jpg")
            if not dst_img.exists() and src.exists():
                if args.symlink:
                    os.symlink(src.resolve(), dst_img)
                else:
                    shutil.copy2(src, dst_img)
            # labels
            lines = []
            for a in rec["anns"]:
                if a.get("iscrowd", 0):
                    continue
                x, y, w, h = a["bbox"]          # COCO: top-left x,y + w,h (pixels)
                if w <= 0 or h <= 0:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                lines.append(f"{id2idx[a['category_id']]} "
                             f"{cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
            (out / "labels" / sp / (stem + ".txt")).write_text("\n".join(lines))
            counts[sp] += 1

    # --- data.yaml (ultralytics). NOTE: 'val' points to val; test stays held out. ---
    yaml = (f"path: {out.resolve()}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n"
            f"nc: {len(names)}\n"
            f"names: {names}\n")
    (out / "data.yaml").write_text(yaml)
    (out / "classes.txt").write_text("\n".join(names))

    # --- manifests / reports (reproducibility + leakage proof) ---
    (out / "split_manifest.json").write_text(json.dumps(
        {"seed": args.seed, "ratios": [r_train, r_val, r_test],
         "video_assignment": assign,
         "counts_images": dict(counts),
         "n_videos": n}, indent=2))
    report = [
        "OFFICIAL SPLIT LEAKAGE CHECK",
        f"Videos in official train: {len(off_train_vids)}",
        f"Videos in official val:   {len(off_val_vids)}",
        f"Videos in BOTH (leaked):  {len(shared)}",
        f"-> {sorted(shared)[:20]}{' ...' if len(shared) > 20 else ''}",
        "",
        "OUR VIDEO-DISJOINT SPLIT",
        f"Total videos: {n}  images: {sum(counts.values())}",
        f"Train/val/test images: {counts['train']}/{counts['val']}/{counts['test']}",
        f"Video overlap across our splits: "
        f"{len(set().union(*[{v for v,s in assign.items() if s==k} for k in ['train','val','test']]))} "
        f"(should equal {n}; disjoint by construction)",
    ]
    (out / "leakage_report.txt").write_text("\n".join(report))
    print("\n".join(report))
    print(f"\nDone. YOLO dataset at: {out}")


if __name__ == "__main__":
    main()