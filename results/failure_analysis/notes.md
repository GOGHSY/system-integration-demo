# Failure analysis notes

`failure_cases.csv` columns: `image_id, object_id, expected_class,
predicted_class, confidence, failure_type, observation`.

## `failure_type` taxonomy (not exhaustive -- add new values as observed)

- `depth_smoothing` -- monocular depth estimation over-smooths a sharp edge,
  e.g. a cardboard box's corner blurs into a gradual curve and reads as
  cylindrical. Called out explicitly in the project roadmap as an expected
  failure mode worth watching for.
- `occlusion`
- `poor_segmentation`
- `incorrect_bbox`
- `background_interference`
- `insufficient_context`
- `ambiguous_geometry`
- `low_confidence`
- `other`

## Logging a failure

```python
from failure_log import log_failure
log_failure(
    image_id="shelf_003", object_id=2,
    expected_class="Cuboid", predicted_class="Cylindrical",
    confidence=0.61, failure_type="depth_smoothing",
    observation="box corner smoothed out in depth crop, edge gradient low",
)
```

Save a representative crop for a logged failure into `examples/`, named
`<image_id>_<object_id>.png`.

## Findings (2026-09-03, real classifier, `test_1353.jpg`, 50 proposals)

Manual visual review of all 50 object crops against Pranaya's real classifier
(`GEOMETRY_CLASSIFIER_CHECKPOINT=real`), cross-checking predicted shape
against what the crop actually shows. This is a spot-check on one image, not
a scored benchmark (no ground-truth label set exists for this component --
see README §8) -- but every prediction was inspected, not just the failures.

**Overwhelming majority correct**: 2L/20oz bottles -> Cylindrical, 12-pack
cardboard cases -> Cuboid, consistently, including at confidences as low as
0.46-0.58 (low confidence tracked genuine visual ambiguity in the crop, not
random noise -- a good sign for the confidence score being meaningful).

**4 failures found and logged** (`failure_cases.csv`), two distinct causes:

1. **Flat objects read as Cuboid** (objects #10, #30 -- same physical price
   tag, proposed twice by MobileSAM and misclassified both times). The
   classifier has no trouble with genuinely flat labels seen face-on
   elsewhere in the image; this one is a small shelf-edge paper tag with a
   raised plastic holder, giving it just enough apparent thickness/shadow to
   read as a shallow box. Suggests the Flat/Cuboid boundary is where this
   classifier is weakest, not Cylindrical/Cuboid.

2. **Bottles clipped at the image border read as Cuboid** (objects #4, #43).
   The brief specifically calls out depth-map smoothing at a box's corner as
   an expected failure mode (sharp corner -> gradual curve -> false
   Cylindrical). What was actually observed here runs the *opposite*
   direction and has a different mechanism: MobileSAM proposals cut off by
   the frame edge leave only a bottle's near-planar label strip in the crop,
   with the curved silhouette edges outside the box entirely -- so the
   geometry features never see the curvature that would say "Cylindrical".
   Same underlying idea as the brief's concern (edge/curvature information
   goes missing before the classifier sees it), different proximate cause
   (frame clipping vs. depth-map over-smoothing). No genuine
   depth-map-smoothing case (sharp real object corner blurring into a curve
   away from any image edge) turned up in this image; worth checking a wider
   image set before concluding it's rare rather than just absent here.

**Not fixed, flagged only** (out of scope for this pass): dropping
proposals whose bbox touches the image border, or padding differently near
edges, would likely remove failure type 2 -- a `pipeline.py` change, not a
classifier one. Not made here since it changes recall (a real edge object
would also get dropped), and there's no labeled set yet to check whether
the trade-off is worth it.

## Findings, round 2 (2026-09-03, real classifier, `test_1764.jpg` + `test_2359.jpg`, 99 proposals)

Same manual-review method, two more real images, different product categories
(feminine hygiene aisle -- almost entirely boxes; soap/body-wash aisle -- a
mix of bottles and boxed bar soap).

**`test_1764.jpg` (49 objects, ~all boxed products)**: essentially all
correct -- every Tampax/Always/Asda box read as Cuboid, the one bottle-shaped
lotion in frame read as Cylindrical. No failures logged from this image; it's
the cleanest run of the three checked so far, consistent with it being almost
entirely one shape class.

**`test_2359.jpg` (50 objects, bottles + boxed bar soap)**: Dove/Yardley/Caress
*bar soap* boxes (not bottles, despite the aisle being mostly liquid soap)
correctly read as Cuboid at high confidence (0.81-0.88) -- good, no bottle/box
confusion here despite my own initial guess that these might be pump bottles.
Two new failures logged:

3. **Box read as Cylindrical** (object #7, `test_2359`) -- a Lever soap box,
   clearly rectangular, misread as Cylindrical (0.47, borderline uncertain).
   This is the first occurrence, across all 150 objects checked over 3
   images, of the *specific* failure direction the brief names (box ->
   false-cylindrical). Exact cause not isolated -- could be depth smoothing,
   could be the box's glossy/rounded-corner design, or glare.
4. **Non-product background misread as a shape** (object #2, `test_2359`) --
   a MobileSAM proposal landed on the store's ceiling/rafters, not a product
   at all, and still got a moderately confident (0.51) Cylindrical label
   instead of a clear low-confidence rejection. This is a Stage-1
   (unfiltered-proposals) problem more than a classifier problem -- see
   README §8 -- but it shows confidence alone won't reliably filter
   non-object proposals out of the demo.

**Running total: 6 failures logged across 3 images / 149 valid objects
(~4% of inspected predictions)**, none of them a confident wrong answer above
~0.6 -- every logged failure is at or near the 0.40-0.47 uncertainty band,
which is the one pattern holding across all three images: low confidence
here has consistently meant "actually ambiguous," not "arbitrary."
