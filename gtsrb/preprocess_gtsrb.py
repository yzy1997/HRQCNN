import os
import csv
import glob
import json
import pickle
import argparse
from collections import defaultdict
from multiprocessing import Pool
from PIL import Image


# =========================================================
# utils
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def norm_key(s: str):
    return s.replace("\ufeff", "").strip().lower()


# =========================================================
# locate GTSRB root
# =========================================================
def locate_gtsrb_roots(dataset_root: str):
    dataset_root = os.path.abspath(dataset_root)

    train_root = None
    test_root = None

    direct_train_candidates = [
        os.path.join(dataset_root, "Final_Training", "Images"),
        os.path.join(dataset_root, "Final_Training"),
        os.path.join(dataset_root, "Training"),
    ]
    for c in direct_train_candidates:
        if os.path.isdir(c):
            digit_dirs = [d for d in os.listdir(c) if d.isdigit()]
            if digit_dirs:
                train_root = c
                break

    if train_root is None:
        for dirpath, dirnames, filenames in os.walk(dataset_root):
            digit_dirs = [d for d in dirnames if d.isdigit()]
            if digit_dirs:
                ok = False
                for d in digit_dirs[:5]:
                    csvs = glob.glob(os.path.join(dirpath, d, "GT-*.csv"))
                    if csvs:
                        ok = True
                        break
                if ok:
                    train_root = dirpath
                    break

    direct_test_candidates = [
        os.path.join(dataset_root, "Final_Test", "Images"),
        os.path.join(dataset_root, "Final_Test"),
        os.path.join(dataset_root, "Test"),
    ]
    for c in direct_test_candidates:
        if os.path.isdir(c):
            files = [f.lower() for f in os.listdir(c)]
            if any("gt-final_test" in f and f.endswith(".csv") for f in files):
                test_root = c
                break

    if test_root is None:
        for dirpath, dirnames, filenames in os.walk(dataset_root):
            lower_files = [f.lower() for f in filenames]
            if any("gt-final_test" in f and f.endswith(".csv") for f in lower_files):
                test_root = dirpath
                break

    if train_root is None:
        raise FileNotFoundError(f"Could not locate GTSRB training root under: {dataset_root}")
    if test_root is None:
        raise FileNotFoundError(f"Could not locate GTSRB test root under: {dataset_root}")

    return train_root, test_root


# =========================================================
# parse annotations
# =========================================================
def parse_roi(row):
    x1 = int(row["roi.x1"])
    y1 = int(row["roi.y1"])
    x2 = int(row["roi.x2"])
    y2 = int(row["roi.y2"])
    return [x1, y1, x2, y2]


def read_training_annotations(train_root: str):
    samples = []

    class_dirs = []
    for d in sorted(os.listdir(train_root)):
        full = os.path.join(train_root, d)
        if os.path.isdir(full) and d.isdigit():
            class_dirs.append(full)

    if not class_dirs:
        raise RuntimeError(f"No class directories found under training root: {train_root}")

    for class_dir in class_dirs:
        csv_files = sorted(glob.glob(os.path.join(class_dir, "GT-*.csv")))
        if not csv_files:
            continue

        csv_path = csv_files[0]
        default_class = int(os.path.basename(class_dir))

        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                row = {norm_key(k): v.strip() for k, v in row.items()}
                if "filename" not in row:
                    continue

                class_id = int(row["classid"]) if "classid" in row and row["classid"] != "" else default_class
                filename = row["filename"]
                img_path = os.path.join(class_dir, filename)

                if not os.path.isfile(img_path):
                    continue

                roi = parse_roi(row)
                stem = os.path.splitext(filename)[0]
                track = stem.split("_")[0] if "_" in stem else stem

                samples.append({
                    "split": "train",
                    "path": img_path,
                    "orig_label": class_id,
                    "roi": roi,
                    "track_id": f"{class_id}_{track}",
                    "filename": filename,
                })

    if len(samples) == 0:
        raise RuntimeError("No training samples were loaded.")

    return samples


def find_test_csv(test_root: str):
    csv_candidates = []
    for f in os.listdir(test_root):
        fl = f.lower()
        if "gt-final_test" in fl and f.endswith(".csv"):
            csv_candidates.append(os.path.join(test_root, f))
    if csv_candidates:
        return sorted(csv_candidates)[0]

    for dirpath, dirnames, filenames in os.walk(test_root):
        for f in filenames:
            fl = f.lower()
            if "gt-final_test" in fl and f.endswith(".csv"):
                return os.path.join(dirpath, f)

    raise FileNotFoundError(f"Could not find GT-final_test*.csv under {test_root}")


def read_test_annotations(test_root: str):
    samples = []

    csv_path = find_test_csv(test_root)
    image_dir = os.path.dirname(csv_path)

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            row = {norm_key(k): v.strip() for k, v in row.items()}
            if "filename" not in row:
                continue

            if "classid" not in row or row["classid"] == "":
                raise RuntimeError(
                    f"Test CSV does not contain ClassId column: {csv_path}. "
                    "Cannot compute final test accuracy without labels."
                )

            class_id = int(row["classid"])
            filename = row["filename"]
            img_path = os.path.join(image_dir, filename)
            if not os.path.isfile(img_path):
                continue

            roi = parse_roi(row)

            samples.append({
                "split": "test",
                "path": img_path,
                "orig_label": class_id,
                "roi": roi,
                "track_id": os.path.splitext(filename)[0],
                "filename": filename,
            })

    if len(samples) == 0:
        raise RuntimeError("No test samples were loaded.")

    return samples


# =========================================================
# label mapping
# =========================================================
def build_label_mapping(train_samples, test_samples):
    orig_classes = sorted(set(s["orig_label"] for s in train_samples) | set(s["orig_label"] for s in test_samples))
    label_map = {str(c): int(c) for c in orig_classes}
    return label_map


# =========================================================
# image preprocessing
# =========================================================
def process_one(args):
    sample, out_dir, img_size, use_roi, output_ext, quality = args

    split = sample["split"]
    orig_path = sample["path"]
    orig_label = int(sample["orig_label"])
    roi = sample["roi"]
    filename = sample["filename"]

    if split == "train":
        stem = os.path.splitext(filename)[0]   # XXXXX_YYYYY
        out_name = f"{orig_label:05d}_{stem}.{output_ext}"
    else:
        stem = os.path.splitext(filename)[0]   # 00000
        out_name = f"{stem}.{output_ext}"

    save_dir = os.path.join(out_dir, split)
    ensure_dir(save_dir)
    save_path = os.path.join(save_dir, out_name)

    try:
        img = Image.open(orig_path).convert("RGB")

        if use_roi and roi is not None:
            x1, y1, x2, y2 = roi
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.width, x2)
            y2 = min(img.height, y2)
            if x2 > x1 and y2 > y1:
                img = img.crop((x1, y1, x2, y2))

        img = img.resize((img_size, img_size), Image.BILINEAR)

        if output_ext.lower() in ["jpg", "jpeg"]:
            img.save(save_path, quality=quality)
        else:
            img.save(save_path)

        return {
            "path": save_path,
            "label": orig_label,
            "orig_label": orig_label,
            "filename": filename,
            "track_id": sample["track_id"],
            "roi": roi,
            "orig_path": orig_path,
            "split": split,
        }, None

    except Exception as e:
        return None, {
            "path": orig_path,
            "split": split,
            "error": str(e),
        }


# =========================================================
# main
# =========================================================
def main():
    parser = argparse.ArgumentParser("Preprocess GTSRB: crop ROI and resize to cached images")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/GTSRB",
        help="Root folder of GTSRB",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="data/GTSRB_cache_64",
        help="Output cache root",
    )
    parser.add_argument("--img_size", type=int, default=64, help="Output image size")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for preprocessing")
    parser.add_argument("--no_roi", action="store_true", help="Do not crop by ROI")
    parser.add_argument(
        "--output_ext",
        type=str,
        default="png",
        choices=["png", "jpg", "jpeg"],
        help="Cached image format",
    )
    parser.add_argument("--jpeg_quality", type=int, default=95, help="JPEG quality if output_ext is jpg/jpeg")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    output_root = os.path.abspath(args.output_root)
    meta_dir = os.path.join(output_root, "meta")

    ensure_dir(output_root)
    ensure_dir(meta_dir)
    ensure_dir(os.path.join(output_root, "train"))
    ensure_dir(os.path.join(output_root, "test"))

    print("=" * 100)
    print("Locating GTSRB dataset ...")
    print("=" * 100)
    train_root, test_root = locate_gtsrb_roots(dataset_root)
    print(f"[GTSRB] training root: {train_root}")
    print(f"[GTSRB] test root    : {test_root}")

    print("\n" + "=" * 100)
    print("Reading annotations ...")
    print("=" * 100)
    train_samples = read_training_annotations(train_root)
    test_samples = read_test_annotations(test_root)

    print(f"Loaded train samples: {len(train_samples)}")
    print(f"Loaded test  samples: {len(test_samples)}")

    label_map = build_label_mapping(train_samples, test_samples)

    print("\n" + "=" * 100)
    print("Preprocessing images ...")
    print("=" * 100)
    tasks = []
    for s in train_samples:
        tasks.append((s, output_root, args.img_size, not args.no_roi, args.output_ext, args.jpeg_quality))
    for s in test_samples:
        tasks.append((s, output_root, args.img_size, not args.no_roi, args.output_ext, args.jpeg_quality))

    processed_train = []
    processed_test = []
    errors = []

    with Pool(processes=args.num_workers) as pool:
        for i, (result, err) in enumerate(pool.imap_unordered(process_one, tasks), 1):
            if err is not None:
                errors.append(err)
            else:
                if result["split"] == "train":
                    processed_train.append((result["path"], result["label"]))
                else:
                    processed_test.append((result["path"], result["label"]))

            if i % 1000 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] processed ...")

    processed_train.sort(key=lambda x: x[0])
    processed_test.sort(key=lambda x: x[0])

    print("\n" + "=" * 100)
    print("Saving meta files ...")
    print("=" * 100)
    train_pkl = os.path.join(meta_dir, "samples_train.pkl")
    test_pkl = os.path.join(meta_dir, "samples_test.pkl")
    label_json = os.path.join(meta_dir, "label_map.json")
    info_json = os.path.join(meta_dir, "info.json")
    errors_json = os.path.join(meta_dir, "errors.json")

    save_pickle(processed_train, train_pkl)
    save_pickle(processed_test, test_pkl)
    save_json(label_map, label_json)

    info = {
        "dataset_root": dataset_root,
        "output_root": output_root,
        "img_size": args.img_size,
        "use_roi": (not args.no_roi),
        "output_ext": args.output_ext,
        "train_count": len(processed_train),
        "test_count": len(processed_test),
        "error_count": len(errors),
    }
    save_json(info, info_json)
    save_json(errors, errors_json)

    print(f"Saved train list -> {train_pkl}")
    print(f"Saved test list  -> {test_pkl}")
    print(f"Saved label map  -> {label_json}")
    print(f"Saved info       -> {info_json}")
    print(f"Saved errors     -> {errors_json}")

    print("\n" + "=" * 100)
    print("Done")
    print("=" * 100)
    print(f"Train cached images: {len(processed_train)}")
    print(f"Test  cached images: {len(processed_test)}")
    print(f"Errors             : {len(errors)}")

    # print per-class counts
    train_counts = defaultdict(int)
    test_counts = defaultdict(int)
    for _, y in processed_train:
        train_counts[y] += 1
    for _, y in processed_test:
        test_counts[y] += 1

    print("\n" + "=" * 100)
    print(f"{'Class':<10} {'Train':<12} {'Test':<12}")
    print("-" * 100)
    for c in sorted(label_map.values()):
        print(f"{c:<10} {train_counts[c]:<12} {test_counts[c]:<12}")
    print("=" * 100)


if __name__ == "__main__":
    main()