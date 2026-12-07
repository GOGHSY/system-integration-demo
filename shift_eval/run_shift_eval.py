"""
Run after label_app.py is finished (or partially done -- only labeled crops
are used). For every labeled crop, extracts the SAME box from all 4
official_eval conditions (original/color_shift/texture_noise/background_swap
-- identical layout, only pixels differ) and runs both the Real-Trained and
Synthetic-Trained classifiers, comparing to your hand labels.

Reports per-condition, per-classifier shape accuracy -- honestly, with the
sample size disclosed. "Unsure"/skipped crops are excluded.

Run: python3 run_shift_eval.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_THIS_DIR, "..", "src")
sys.path.insert(0, _SRC_DIR)

from classifier import build_geometry_classifier  # noqa: E402

MANIFEST_PATH = os.path.join(_THIS_DIR, "manifest.json")
LABELS_PATH = os.path.join(_THIS_DIR, "labels.json")
OFFICIAL_EVAL_DIR = os.path.join(_THIS_DIR, "official_eval")
CONDITIONS = ["original", "color_shift", "texture_noise", "background_swap"]
CLASS_NAMES = ["Flat", "Cylindrical", "Cuboid", "Irregular"]


def crop_from_condition(condition: str, image_stem: str, padded_bbox_px: list[int]) -> np.ndarray | None:
    img_path = os.path.join(OFFICIAL_EVAL_DIR, condition, "images", "val", f"{image_stem}.jpg")
    if not os.path.exists(img_path):
        return None
    img = np.array(Image.open(img_path).convert("RGB"))
    px1, py1, px2, py2 = padded_bbox_px
    px1, py1 = max(0, px1), max(0, py1)
    px2, py2 = min(img.shape[1], px2), min(img.shape[0], py2)
    if px2 <= px1 or py2 <= py1:
        return None
    return img[py1:py2, px1:px2]


def main():
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    if not os.path.exists(LABELS_PATH):
        print("No labels.json found -- run label_app.py first.")
        return
    with open(LABELS_PATH) as f:
        raw_labels = json.load(f)

    labeled = {cid: lbl for cid, lbl in raw_labels.items() if lbl in CLASS_NAMES}
    n_skipped = len(raw_labels) - len(labeled)
    print(f"{len(labeled)} usable labels ({n_skipped} skipped/unsure excluded), out of {len(manifest)} sampled.")
    if len(labeled) < 10:
        print("Too few labels to report a meaningful number yet -- keep labeling.")
        return

    print("\nLoading Real-Trained and Synthetic-Trained classifiers (DINOv2 load takes ~15-30s each)...")
    classifiers = {
        "Real-Trained": build_geometry_classifier("real"),
        "Synthetic-Trained": build_geometry_classifier("synthetic"),
    }

    results = {mode: {cond: {"correct": 0, "total": 0} for cond in CONDITIONS} for mode in classifiers}

    for i, (crop_id, true_label) in enumerate(labeled.items()):
        entry = manifest[crop_id]
        for cond in CONDITIONS:
            crop = crop_from_condition(cond, entry["image_stem"], entry["padded_bbox_px"])
            if crop is None or crop.size == 0:
                continue
            for mode, clf in classifiers.items():
                try:
                    pred = clf.predict(crop, None, mask=None)
                except Exception as e:
                    print(f"  [WARN] {mode}/{cond}/{crop_id}: {e}")
                    continue
                results[mode][cond]["total"] += 1
                if pred["label"] == true_label:
                    results[mode][cond]["correct"] += 1
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{len(labeled)} crops processed")

    print("\n" + "=" * 70)
    print(f"CLASSIFIER SHAPE ACCURACY UNDER VISUAL SHIFT  (N={len(labeled)} hand-labeled crops)")
    print("=" * 70)
    print(f"{'Condition':<18}{'Real-Trained':<18}{'Synthetic-Trained':<18}")
    summary = {}
    for cond in CONDITIONS:
        row = {}
        for mode in classifiers:
            r = results[mode][cond]
            acc = r["correct"] / r["total"] if r["total"] else float("nan")
            row[mode] = acc
        summary[cond] = row
        print(f"{cond:<18}{row['Real-Trained']:<18.1%}{row['Synthetic-Trained']:<18.1%}")

    out_path = os.path.join(_THIS_DIR, "shift_eval_result.json")
    with open(out_path, "w") as f:
        json.dump({"n_labeled": len(labeled), "n_skipped": n_skipped, "results": results, "summary": summary}, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
