# 📘 Pranaya's Classifier Integration Guide for Nimesh

**Author:** Pranaya Shrestha  
**Target Recipient:** Nimesh  
**Project:** PS-1 Class-Agnostic Geometric Primitive Analysis  

---

## Directory Structure Overview

Everything you need for Stage 2 geometric primitive classification is self-contained inside the `Pranaya_to_Nimesh/` bundle:

```text
Pranaya_to_Nimesh/
│
├── synthetic_classifier.py       # Reusable Synthetic-Trained Classifier Module
├── real_classifier.py            # Reusable Real-Trained Classifier Module
│
├── synthetic_model.pkl           # Synthetic-Trained Model Checkpoint
├── real_model.pkl                # Real-Trained Model Checkpoint
│
├── src/                          # Feature Extraction, Fusion & Helper Engines
│   ├── feature_extractor_v2.py   # Depth Anything V2 + 35-D Geometry Extractor
│   ├── fusion_engine.py          # Modality Equalized Projection & Ensembles
│   ├── pipeline_c.py             # Pipeline C Backbone
│   └── generalized_champion.py   # Generalized Champion Pipeline
│
└── Nimesh_guide.md               # This Integration Guide
```

---

##  A. What Pranaya Is Providing

1. **`synthetic_classifier.py`** (`SyntheticClassifier`):
   * Loads `synthetic_model.pkl`.
   * Trained on **100% procedural synthetic scenes** (0 manual annotations).
   * Used for the **Sim-to-Real Domain Generalization Benchmark**.
2. **`real_classifier.py`** (`RealClassifier`):
   * Loads `real_model.pkl`.
   * Trained on **real supermarket shelf crops**.
   * Used as the **Frozen Real-Trained Baseline System**.

Both modules automatically handle:
* **DINOv2 ViT-S/14** ($768\text{-D}$) visual embedding extraction.
* **Depth Anything V2** monocular depth estimation and $35\text{-D}$ geometric feature extraction.
* Feature projection, ensemble voting, and calibrated probability outputs.

---

##  B. Expected Pipeline Integration Flow

In your end-to-end pipeline (`pipeline.py` / `app.py`), connect your Stage 1 detector to Pranaya's Stage 2 classifier:

```text
               ┌────────────────────────────────────────────────────────┐
               │              Input High-Res Shelf Image RGB            │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │    STAGE 1: Object Proposal Detector (Nimesh)         │
               │    - Mask R-CNN ResNet-50-FPN / MobileSAM             │
               │    - Score Threshold >= 0.40, NMS IoU = 0.40           │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │    BOUNDING BOX & MASK EXTRACTION                      │
               │    - Bounding Box: [x1, y1, x2, y2]                    │
               │    - Binary Segmentation Mask: (H_box, W_box)          │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │ ⚠️ CRITICAL: 15% CONTEXT PADDING                      │
               │    pad_x = int((x2 - x1) * 0.15)                       │
               │    pad_y = int((y2 - y1) * 0.15)                       │
               │    cx1 = max(0, x1 - pad_x); cx2 = min(W, x2 + pad_x) │
               │    cy1 = max(0, y1 - pad_y); cy2 = min(H, y2 + pad_y) │
               │    rgb_crop  = img_rgb[cy1:cy2, cx1:cx2]               │
               │    crop_mask = mask_full[cy1:cy2, cx1:cx2]             │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │    STAGE 2: Primitive Classifier (Pranaya)             │
               │    - Option A: RealClassifier()                        │
               │    - Option B: SyntheticClassifier()                   │
               │    - classifier.predict(rgb_crop, mask=crop_mask)      │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │    FINAL OUTPUT                                        │
               │    - Geometric Primitive: Flat/Cylindrical/Cuboid/Irr  │
               │    - Calibrated Confidence (0.0 to 1.0)                │
               │    - 4-Class Probability Distribution                  │
               │    - Uncertainty Flag (True if Low Confidence)         │
               └────────────────────────────────────────────────────────┘
```

---

##  C. Example Usage Code

### Option 1: Using the Real-Trained Classifier (Baseline)

```python
import cv2
from real_classifier import RealClassifier, CLASS_NAMES

# 1. Initialize once at application startup (auto-loads real_model.pkl)
real_clf = RealClassifier()

# 2. Extract 15% padded crop and local mask from detector
# rgb_crop: np.ndarray (H, W, 3) in RGB format (uint8)
# local_mask: np.ndarray (H, W) boolean/uint8 mask (optional but recommended)
result = real_clf.predict(rgb_crop=rgb_crop, depth_crop=None, mask=local_mask)

print("Predicted Primitive :", result["class"])         # e.g., 'Cuboid'
print("Class Index (0-3)   :", result["class_idx"])     # e.g., 2
print("Confidence          :", result["confidence"])    # e.g., 0.9124 (0.0 to 1.0)
print("Class Probabilities :", result["probabilities"]) # e.g., {'Flat': 0.01, 'Cylindrical': 0.03, 'Cuboid': 0.91, 'Irregular': 0.05}
print("Is Uncertain?       :", result["uncertain"])     # e.g., False
```

---

### Option 2: Using the Synthetic-Trained Classifier (Sim-to-Real)

```python
import cv2
from synthetic_classifier import SyntheticClassifier, CLASS_NAMES

# 1. Initialize once at application startup (auto-loads synthetic_model.pkl)
syn_clf = SyntheticClassifier()

# 2. Run prediction on the 15% padded crop
result = syn_clf.predict(rgb_crop=rgb_crop, depth_crop=None, mask=local_mask)

print("Predicted Primitive :", result["class"])         # e.g., 'Cylindrical'
print("Class Index (0-3)   :", result["class_idx"])     # e.g., 1
print("Confidence          :", result["confidence"])    # e.g., 0.8540
print("Class Probabilities :", result["probabilities"])
print("Is Uncertain?       :", result["uncertain"])
```

---

##  D. Input & Output Contract

### **Inputs (`.predict()` arguments)**
* `rgb_crop` (*required*, `np.ndarray` of shape `(H, W, 3)`, dtype `uint8`):  
  The 15% context-padded object crop in **RGB format** (`cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)`).
* `depth_crop` (*optional*, `np.ndarray` of shape `(H, W)`, dtype `float32`):  
  Metric depth map crop. If `None` (default), the module automatically predicts depth via Depth Anything V2.
* `mask` (*optional*, `np.ndarray` of shape `(H, W)`, dtype `uint8` or `bool`):  
  Binary foreground segmentation mask for the detected item.

### **Outputs (Returned `dict`)**
```json
{
  "class": "Cuboid",
  "class_idx": 2,
  "confidence": 0.9124,
  "probabilities": {
    "Flat": 0.0112,
    "Cylindrical": 0.0251,
    "Cuboid": 0.9124,
    "Irregular": 0.0513
  },
  "uncertain": false,
  "debug": {
    "depth_reliability": 0.8421,
    "clean_depth": "<np.ndarray (H, W)>",
    "eroded_mask": "<np.ndarray (H, W)>",
    "fused_vector": "<np.ndarray (64,)>"
  }
}
```

---

##  E. Important Integration Constraints

1. **Class Ordering**:  
   Strict 4-class ordering is preserved across both models:
   ```python
   CLASS_NAMES = ["Flat", "Cylindrical", "Cuboid", "Irregular"]
   # Index 0: Flat
   # Index 1: Cylindrical
   # Index 2: Cuboid
   # Index 3: Irregular
   ```
2. **Context Padding**:  
   Always apply **15% padding** around detected bounding boxes. Geometric surface normals and boundary depth steps rely on surrounding shelf context.
3. **Uncertainty Guardrails**:
   * `SyntheticClassifier`: Confidence $< 0.40 \rightarrow$ `uncertain = True`
   * `RealClassifier`: Confidence $< 0.45 \rightarrow$ `uncertain = True`
4. **Model Selection in UI**:  
   In `app.py`, allow evaluators to toggle between:
   * **Real Model:** `RealClassifier()`
   * **Synthetic Model:** `SyntheticClassifier()`

---

##  F. Required Dependencies

```bash
pip install torch torchvision numpy opencv-python pillow scikit-learn transformers
```

---

##  G. Verification Status

Both modules can be run standalone from inside `Pranaya_to_Nimesh/`:
* `python synthetic_classifier.py` $\rightarrow$ **[OK] Test Passed** (Dummy + Real Crop tested)
* `python real_classifier.py` $\rightarrow$ **[OK] Test Passed** (Dummy + Real Crop tested)
