"""
Samples N objects from official_eval/original (40 images, 6,035 boxes total,
identical box layout across all 4 perturbation conditions), crops each with
the same 15% padding the main pipeline uses, and writes:
  - crops/<crop_id>.png            (for the labeling app to show)
  - manifest.json                  (crop_id -> {image, bbox_norm, bbox_px})

Run once. label_app.py reads crops/ + manifest.json next.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
from PIL import Image

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DIR = os.path.join(_THIS_DIR, "official_eval", "original")
OUT_CROPS_DIR = os.path.join(_THIS_DIR, "crops")
MANIFEST_PATH = os.path.join(_THIS_DIR, "manifest.json")

SAMPLE_SIZE = int(os.environ.get("SHIFT_EVAL_SAMPLE_SIZE", "120"))
PADDING_RATIO = 0.15
SEED = 42


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def expand_bbox(x1, y1, x2, y2, img_w, img_h, padding_ratio=PADDING_RATIO):
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = w * padding_ratio, h * padding_ratio
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(img_w, x2 + pad_x),
        min(img_h, y2 + pad_y),
    )


def main():
    images_dir = os.path.join(ORIGINAL_DIR, "images", "val")
    labels_dir = os.path.join(ORIGINAL_DIR, "labels", "val")
    stems = sorted(f[:-4] for f in os.listdir(labels_dir) if f.endswith(".txt"))

    all_boxes = []  # (stem, box_idx, cx, cy, w, h)
    for stem in stems:
        with open(os.path.join(labels_dir, f"{stem}.txt")) as f:
            for i, line in enumerate(f):
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, cx, cy, w, h = parts[:5]
                all_boxes.append((stem, i, float(cx), float(cy), float(w), float(h)))

    print(f"Found {len(all_boxes)} boxes across {len(stems)} images.")

    rng = random.Random(SEED)
    # Stratify roughly evenly across images so the sample isn't dominated by one dense shelf photo.
    by_image = {}
    for entry in all_boxes:
        by_image.setdefault(entry[0], []).append(entry)
    per_image_quota = max(1, SAMPLE_SIZE // len(by_image))

    sample = []
    for stem, boxes in by_image.items():
        rng.shuffle(boxes)
        sample.extend(boxes[:per_image_quota])
    rng.shuffle(sample)
    sample = sample[:SAMPLE_SIZE]

    os.makedirs(OUT_CROPS_DIR, exist_ok=True)
    manifest = {}
    for stem, box_idx, cx, cy, w, h in sample:
        img_path = os.path.join(images_dir, f"{stem}.jpg")
        if not os.path.exists(img_path):
            continue
        img = np.array(Image.open(img_path).convert("RGB"))
        img_h, img_w = img.shape[:2]
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, img_w, img_h)
        px1, py1, px2, py2 = (int(round(v)) for v in expand_bbox(x1, y1, x2, y2, img_w, img_h))
        if px2 <= px1 or py2 <= py1:
            continue
        crop_id = f"{stem}__box{box_idx}"
        crop = img[py1:py2, px1:px2]
        Image.fromarray(crop).save(os.path.join(OUT_CROPS_DIR, f"{crop_id}.png"))
        manifest[crop_id] = {
            "image_stem": stem,
            "box_idx": box_idx,
            "bbox_norm": [cx, cy, w, h],
            "padded_bbox_px": [px1, py1, px2, py2],
        }

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Sampled {len(manifest)} crops -> {OUT_CROPS_DIR}")
    print(f"Manifest -> {MANIFEST_PATH}")
    print("Next: run label_app.py to hand-label each crop's shape.")


if __name__ == "__main__":
    main()
