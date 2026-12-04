# Builds the 10-class long-tailed MTSD subset used in the paper (64x64 crops).
# Same label_map (sorted labels of the full train split), same crop/resize/JPEG
# settings and the same (crop_path, class_index) sample format, but only the
# classes in KEEP_CLASS_IDS are cropped (all other classes are never used).
import os, json, math, pickle, argparse
from multiprocessing import Pool
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/mtsd")
ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
ap.add_argument("--img_size", type=int, default=64)
args = ap.parse_args()

ROOT = args.root
IMG_ROOT = os.path.join(ROOT, "images")
ANNO_DIR = os.path.join(ROOT, "mtsd_v2_fully_annotated", "annotations")
SPLIT_DIR = os.path.join(ROOT, "mtsd_v2_fully_annotated", "splits")
CACHE_ROOT = os.path.join(ROOT, f"mtsd_cache_{args.img_size}")
JPEG_QUALITY = 92
KEEP_CLASS_IDS = {7, 11, 15, 89, 90, 151, 165, 198, 272, 328}


def read_ids(split):
    with open(os.path.join(SPLIT_DIR, f"{split}.txt")) as f:
        return [l.strip() for l in f if l.strip()]


def load_objs(img_id):
    p = os.path.join(ANNO_DIR, img_id + ".json")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8", errors="ignore") as f:
        d = json.load(f)
    return [(oi, o) for oi, o in enumerate(d.get("objects", []))
            if o.get("label") is not None and o.get("bbox") is not None]


def crop_one_image(job):
    split, img_id, objs = job  # objs: list of (oi, label, cls_idx, bbox, key)
    img_path = os.path.join(IMG_ROOT, img_id + ".jpg")
    out = []
    if not os.path.exists(img_path):
        return out
    try:
        img = None
        for oi, lab, cls_idx, (x1, y1, x2, y2), key in objs:
            cls_dir = os.path.join(CACHE_ROOT, "images", split, lab)
            out_path = os.path.join(cls_dir, f"{img_id}__{key}__{oi}.jpg")
            if not (os.path.exists(out_path) and os.path.getsize(out_path) > 0):
                if img is None:
                    img = Image.open(img_path).convert("RGB")
                W, H = img.size
                # identical to crop_resize_save() in src/mtsd_dataloader.py
                x1i = max(0, min(math.floor(x1), W - 1)); y1i = max(0, min(math.floor(y1), H - 1))
                x2i = max(0, min(math.ceil(x2), W - 1));  y2i = max(0, min(math.ceil(y2), H - 1))
                if x2i <= x1i:
                    x2i = min(W - 1, x1i + 1)
                if y2i <= y1i:
                    y2i = min(H - 1, y1i + 1)
                os.makedirs(cls_dir, exist_ok=True)
                c = img.crop((x1i, y1i, x2i + 1, y2i + 1)).resize((args.img_size, args.img_size), Image.BILINEAR)
                c.save(out_path, quality=JPEG_QUALITY, optimize=True)
            out.append((out_path, cls_idx))
    except Exception as e:
        print(f"[warn] {img_id}: {e!r}", flush=True)
    return out


def main():
    os.makedirs(os.path.join(CACHE_ROOT, "meta"), exist_ok=True)
    train_ids, val_ids = read_ids("train"), read_ids("val")

    labels = set()
    for i in train_ids:
        labels.update(o["label"] for _, o in load_objs(i))
    label_map = {lab: k for k, lab in enumerate(sorted(labels))}
    with open(os.path.join(CACHE_ROOT, "meta", "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"[label_map] {len(label_map)} classes; kept ids {sorted(KEEP_CLASS_IDS)}", flush=True)

    for split, ids in (("train", train_ids), ("val", val_ids)):
        jobs = []
        for img_id in ids:
            objs = []
            for oi, o in load_objs(img_id):
                lab = o["label"]
                if lab not in label_map or label_map[lab] not in KEEP_CLASS_IDS:
                    continue
                bb = o["bbox"]
                objs.append((oi, lab, label_map[lab],
                             (float(bb["xmin"]), float(bb["ymin"]), float(bb["xmax"]), float(bb["ymax"])),
                             o.get("key", f"obj{oi}")))
            if objs:
                jobs.append((split, img_id, objs))
        print(f"[{split}] images with kept objects: {len(jobs)}", flush=True)
        samples = []
        with Pool(args.workers) as pool:
            for k, res in enumerate(pool.imap(crop_one_image, jobs, chunksize=16), 1):
                samples.extend(res)
                if k % 2000 == 0:
                    print(f"[{split}] {k}/{len(jobs)} images, {len(samples)} crops", flush=True)
        with open(os.path.join(CACHE_ROOT, "meta", f"samples_{split}.pkl"), "wb") as f:
            pickle.dump(samples, f)
        print(f"[{split}] saved {len(samples)} samples", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
