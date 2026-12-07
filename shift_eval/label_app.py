"""
Minimal shape-labeling tool for the 120 sampled official_eval crops.

Run: python3 label_app.py
Opens a local Gradio page. Click a shape button per crop (or Skip / Unsure).
Saves to labels.json after every click -- safe to close and resume later,
already-labeled crops are skipped on restart.
"""
from __future__ import annotations

import json
import os

import gradio as gr

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CROPS_DIR = os.path.join(_THIS_DIR, "crops")
LABELS_PATH = os.path.join(_THIS_DIR, "labels.json")

CLASSES = ["Flat", "Cylindrical", "Cuboid", "Irregular"]


def load_labels() -> dict:
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f:
            return json.load(f)
    return {}


def save_labels(labels: dict) -> None:
    with open(LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)


all_crop_ids = sorted(f[:-4] for f in os.listdir(CROPS_DIR) if f.endswith(".png"))
labels = load_labels()


def remaining_ids():
    return [c for c in all_crop_ids if c not in labels]


def render(idx_list):
    if not idx_list:
        return None, f"All {len(all_crop_ids)} crops labeled. Close this tab -- run run_shift_eval.py next."
    crop_id = idx_list[0]
    img_path = os.path.join(CROPS_DIR, f"{crop_id}.png")
    remaining = len(idx_list)
    done = len(all_crop_ids) - remaining
    status = f"{done}/{len(all_crop_ids)} labeled -- {remaining} remaining -- current: {crop_id}"
    return img_path, status


def label(choice, state):
    idx_list = state
    if idx_list:
        crop_id = idx_list[0]
        if choice is not None:
            labels[crop_id] = choice
            save_labels(labels)
        idx_list = idx_list[1:]
    img, status = render(idx_list)
    return img, status, idx_list


with gr.Blocks(title="Shape Labeling -- official_eval sample") as demo:
    gr.Markdown(
        "## Shape-label the sampled official_eval crops\n"
        "Judge from the RGB crop alone (this is what a human would call it). "
        "Skip if genuinely ambiguous or the crop is unusable."
    )
    state = gr.State(remaining_ids())
    img_out = gr.Image(label="Crop", height=400)
    status_out = gr.Textbox(label="Progress", interactive=False)

    with gr.Row():
        btns = [gr.Button(c) for c in CLASSES]
    with gr.Row():
        skip_btn = gr.Button("Skip / Unusable")
        unsure_btn = gr.Button("Unsure (still exclude)")

    for btn, cls in zip(btns, CLASSES):
        btn.click(lambda s, c=cls: label(c, s), inputs=[state], outputs=[img_out, status_out, state])
    skip_btn.click(lambda s: label(None, s), inputs=[state], outputs=[img_out, status_out, state])
    unsure_btn.click(lambda s: label("Unsure", s), inputs=[state], outputs=[img_out, status_out, state])

    demo.load(lambda s: render(s), inputs=[state], outputs=[img_out, status_out])

if __name__ == "__main__":
    print(f"{len(labels)}/{len(all_crop_ids)} already labeled from a previous run.")
    demo.launch()
