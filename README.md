# System Integration & Interactive Demo

Standalone integration project: raw image -> class-agnostic proposals ->
depth -> geometry classification -> visualization/Gradio demo.

**This is a separate project from the sibling `task_week_4.ipynb` /
`claude.md` notebook one directory up** (different scope, different brief,
different tech stack: MobileSAM + Depth Anything V2 here vs. Grounding
DINO + SAM 2 + RANSAC there). It lives in its own folder so the two don't
get tangled.

Started from an empty folder -- there was no existing `src/pipeline.py`,
`app.py`, Detectron2/MobileSAM integration, or geometry classifier code to
reuse anywhere in this repo, so everything below was built fresh rather
than "integrated" with prior work.

## Pipeline

```
image -> generate_proposals() [MobileSAM, "segment everything"]
      -> generate_depth()     [Depth Anything V2, relative depth]
      -> per proposal: expand_bbox(15%) -> crop RGB + depth -> classifier.predict()
      -> structured result dict
```

## 1. Environment setup

No new dependencies -- everything needed (`torch`, `transformers`,
`ultralytics`, `opencv-python`, `gradio`) was already installed in this
environment. If starting elsewhere:

```bash
pip install torch torchvision transformers ultralytics opencv-python gradio
```

## 2. Required model weights

- **MobileSAM** (`models/mobile_sam.pt`, ~39MB): auto-downloads on first
  `generate_proposals()` call via `ultralytics.SAM("mobile_sam.pt")` if
  network access is available. Already present in `models/` in this repo.
- **Depth Anything V2 (small)**: auto-downloads via the `transformers`
  `depth-estimation` pipeline on first `generate_depth()` call, cached in
  the usual HF cache dir. Override with `DEPTH_MODEL_ID` env var.
- **Geometry classifier**: Pranaya's real/synthetic classifiers, vendored in
  `pranaya_classifier/` -- see section 6.
- **`models/yolov8s_960_swarnim_baseline.pt`**: Swarnim's frozen YOLOv8s
  (960px, single class `"item"`) baseline checkpoint (mAP@50 = 85.3%, per the
  PS-1 roadmap). Not part of the two-stage pipeline itself (Stage 1 here is
  MobileSAM, not YOLO) -- shown side-by-side in `app.py` via
  `src/yolo_baseline.py` purely as the RGB-only, no-geometry comparison
  point.

Missing/broken weights fail with a clear message, not a raw traceback, e.g.:

```text
ERROR: MobileSAM checkpoint not found.
Expected path: /path/to/models/mobile_sam.pt
```

## 3. Run the pipeline (CLI)

```bash
python src/pipeline.py --image path/to/image.jpg
```

Prints one line per detected object (shape, confidence, bbox) and saves
`<name>_annotated.png` / `<name>_depth.png` to `results/figures/` (override
with `--out-dir`). Boxes are color-coded by predicted shape
(`visualize.SHAPE_COLORS`: Cuboid red, Cylindrical blue, Flat green,
Irregular amber) per the PS-1 roadmap's demo spec.

## 4. Run the Gradio app

```bash
python src/app.py
```

Upload an image, pick a classifier (Real-Trained / Synthetic-Trained) from
the radio buttons, see annotated detections, the depth map, Swarnim's
YOLOv8s baseline detections (side-by-side, class-agnostic single-class
`item`, no geometry), and per-object shape + confidence. First inference
with Real/Synthetic loads DINOv2 + Depth Anything V2 + the checkpoint
(~15-30s on CPU); cached per-mode after that (`app.py`'s
`_classifier_cache`), so switching back to an already-used mode is instant
and you don't reload per image. The YOLO baseline panel is best-effort --
if `models/yolov8s_960_swarnim_baseline.pt` is missing, that one panel is
just blank rather than breaking the rest of the demo.

## 5. Expected input/output

- Input: RGB image (`np.ndarray`, HWC, uint8) or any path Gradio/PIL can load.
- Output of `run_pipeline(image)`:
  ```python
  {
      "image": np.ndarray,
      "depth_map": np.ndarray | None,       # relative depth, same H/W as image
      "objects": [
          {
              "object_id": int, "bbox": [x1,y1,x2,y2], "score": float,
              "padded_bbox": [x1,y1,x2,y2],
              "rgb_crop": np.ndarray, "depth_crop": np.ndarray,
              "shape": "Cuboid" | "Cylindrical" | "Flat" | "Irregular",
              "confidence": float,
          },
          ...  # or {"object_id": int, "bbox": ..., "error": str} if that one object failed
      ],
      "error": str,  # only present if proposal/depth generation itself failed
  }
  ```

## 6. Geometry classifier -- Pranaya's real models are wired in

Delivered 2026-09-02 as `Pranaya_to_Nimesh-...zip`, vendored (unzipped) at
`pranaya_classifier/`. `classifier.build_geometry_classifier()` switches
between three implementations:

- No arg / no `GEOMETRY_CLASSIFIER_CHECKPOINT` env var -> `MockGeometryClassifier`
  (random label, no model load). Only used internally by `test_pipeline.py`
  for fast, model-free self-checks -- not offered as a choice in `app.py`
  anymore, since a real classifier now exists and random labels have no
  place in the demo.
- `"real"` -> `PranayaClassifier(mode="real")`, wrapping
  `pranaya_classifier/real_classifier.py`'s `RealClassifier` (DINOv2 +
  Depth Anything V2 + `real_model.pkl`, trained on real shelf crops).
- `"synthetic"` -> `PranayaClassifier(mode="synthetic")`, wrapping
  `synthetic_classifier.py`'s `SyntheticClassifier` (same backbones,
  `synthetic_model.pkl`, trained 100% on Swoham's BlenderProc data -- this is
  the sim-to-real transfer model from the roadmap).
- An actual file path also works (mode inferred from filename), matching the
  original contract.

`PranayaClassifier.predict()` in `classifier.py` adapts their
`{"class", "class_idx", "confidence", "probabilities", "uncertain", "debug"}`
return shape to this project's `{"label", "confidence"}` contract -- nothing
in `pipeline.py` changed. `pipeline.py` now also carries each proposal's
MobileSAM silhouette mask through to `classifier.predict(rgb_crop,
depth_crop, mask=mask_crop)`, since Pranaya's guardrails (solidity check,
Irregular suppression) use a real mask when given one instead of falling
back to a generic rectangle.

**Two bugs found and fixed in the delivered bundle** (flagged to Pranaya):
1. `cv2.ximgproc.guidedFilter` (used for depth cleaning) requires
   `opencv-contrib-python`, not plain `opencv-python`. Swapped in this
   environment (`pip uninstall opencv-python && pip install
   opencv-contrib-python` -- contrib is a strict superset, same `cv2` import,
   nothing else in this repo or the sibling notebook project loses anything).
2. `real_classifier.py` -> `src/pipeline_c.py` imports `src.feature_extractor`
   (no `_v2` suffix), which isn't in the zip at all -- only
   `feature_extractor_v2.py` is. Added `pranaya_classifier/src/feature_extractor.py`
   as a two-line shim aliasing the V2 extractor under the old name (the
   `real_model.pkl` checkpoint loads as a "V2 Champion" model, whose actual
   predict-time path uses the V2 extractor directly anyway -- the missing
   module was only ever touched at `__init__`/`save()` time).

Both `python pranaya_classifier/real_classifier.py` and
`python pranaya_classifier/synthetic_classifier.py` now pass their own
built-in self-tests, and a full `run_pipeline()` pass with each mode was
verified against real shelf images (see section 9).

What's still open with Pranaya: the class-label ordering documented in his
guide (`["Flat", "Cylindrical", "Cuboid", "Irregular"]`) vs. this repo's
original assumed order -- reconciled by using the label *strings* only
everywhere (never positional indices), so it doesn't actually matter, but
worth a sanity check with him regardless.

## 7. Failure analysis

`results/failure_analysis/`:
- `failure_cases.csv` -- one row per logged failure (see `src/failure_log.py:log_failure()`).
- `examples/` -- representative crop images for logged failures.
- `notes.md` -- the `failure_type` taxonomy, including `depth_smoothing`
  (a box's sharp corner blurs into a curve in the depth map and reads as
  cylindrical -- the specific failure mode the project roadmap flags), plus a
  **Findings** section: manual review of all 50 objects from a real shelf
  photo run through the real classifier, 4 logged failures. Two causes found
  -- Flat objects (thin shelf tags) misread as Cuboid, and bottles whose
  MobileSAM proposal is clipped by the image border losing their curvature
  cue and misreading as Cuboid. No genuine depth-map-smoothing case (the
  brief's literal example) turned up in this one image -- reported as such,
  not forced to fit.

## 8. Known limitations

- **Depth Anything V2 gives relative depth only** in `pipeline.py`'s own
  `generate_depth()` -- no metric scale. (Pranaya's classifier can also
  auto-predict its own depth internally if `depth_crop=None` is passed;
  today it's always given ours instead, from the same model ID, to avoid
  running Depth Anything V2 twice per crop.)
- **MobileSAM's automatic ("segment everything") mode is unfiltered** beyond
  NMS dedup -- it will propose shelf tags, price labels, and other small
  non-product regions alongside actual items on a cluttered shelf photo (see
  `results/figures/*_annotated.png` for an example). Now that a real
  classifier is wired in, this is worth revisiting with an actual accuracy
  number to filter against -- not done here, flagged as a suggestion.
- **No accuracy numbers reported here** -- this component has no labeled
  ground truth of its own to score against (that lives in Pranaya's and
  Swoham's evaluation notebooks per the PS-1 roadmap). Live runs so far are
  visual spot-checks only (section 9), not a benchmark. Don't confuse this
  with `task_week_4.ipynb`'s reported numbers, which are from the unrelated
  sibling project.
- **CPU inference is slow with a real classifier**: ~1-1.5s/object on this
  machine (no CUDA) for Real/Synthetic mode -- a 50-object shelf photo takes
  roughly a minute. Mock mode is instant. Fine for a local demo, not for a
  live crowd-facing one.

## 9. Verification (Pranaya integration, 2026-09-02)

- `python pranaya_classifier/real_classifier.py` and
  `.../synthetic_classifier.py` -- both pass their built-in self-tests
  (dummy crop + real crop) after the two fixes in section 6.
- `python src/test_pipeline.py` -- all 4 self-checks pass unchanged.
- `GEOMETRY_CLASSIFIER_CHECKPOINT=real python src/pipeline.py --image ...` --
  full CLI run against a real shelf photo, 50 objects, real (non-random)
  Cuboid/Cylindrical predictions with varying confidence (44-86%), one
  graceful per-object failure.
- Live Gradio app driven via `gradio_client` with `model_choice="Real-Trained
  (Pranaya)"` against a real shelf photo end-to-end over HTTP: bottles
  correctly read as **Cylindrical**, flat price-tag/box regions as
  **Cuboid** -- visually confirmed correct, not just "ran without error".
- Server stopped after verification (`lsof -ti:7860 | xargs kill`) -- not
  left running.
- `GEOMETRY_CLASSIFIER_CHECKPOINT=real` re-run against 2 more real shelf
  photos (`test_1764.jpg`, `test_2359.jpg`, 99 more objects) both via the
  CLI and via `gradio_client` against the live app -- outputs matched
  exactly between the two paths. 6 real failures found and logged across
  all 3 images checked (149 objects); findings in
  `results/failure_analysis/notes.md`.
- Added the YOLOv8s baseline comparison panel to `app.py` (`yolo_baseline.py`,
  standalone CLI + live app both tested against a real image) -- 156
  single-class `"item"` boxes drawn via ultralytics' own `.plot()`.

## Files

```
system_integration_demo/
├── models/
│   ├── mobile_sam.pt                       # MobileSAM checkpoint (auto-downloaded)
│   └── yolov8s_960_swarnim_baseline.pt     # Swarnim's frozen YOLO baseline (reference only, unused by this pipeline)
├── pranaya_classifier/                     # vendored from Pranaya_to_Nimesh-...zip (2026-09-02)
│   ├── real_classifier.py, synthetic_classifier.py
│   ├── real_model.pkl, synthetic_model.pkl
│   ├── src/                                # feature_extractor_v2.py, fusion_engine.py, pipeline_c.py,
│   │                                        #   generalized_champion.py, feature_extractor.py (our shim)
│   └── Nimesh_guide.md                     # Pranaya's integration contract doc
├── src/
│   ├── pipeline.py               # generate_proposals (+ SAM masks), generate_depth, expand_bbox, run_pipeline, CLI
│   ├── classifier.py             # GeometryClassifier interface, MockGeometryClassifier, PranayaClassifier, factory
│   ├── visualize.py              # visualize_predictions, colorize_depth
│   ├── failure_log.py            # log_failure()
│   ├── yolo_baseline.py          # run_yolo_baseline() -- Swarnim's YOLOv8s, RGB-only comparison
│   ├── app.py                    # Gradio demo (Mock/Real/Synthetic selector + YOLO baseline panel)
│   └── test_pipeline.py          # self-check (python src/test_pipeline.py)
├── results/
│   ├── figures/                  # CLI output visualizations
│   └── failure_analysis/         # failure_cases.csv, examples/, notes.md
└── README.md
```
