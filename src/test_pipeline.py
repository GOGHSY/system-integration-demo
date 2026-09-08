from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import pipeline
from classifier import MockGeometryClassifier


def test_expand_bbox_pads_and_clamps():
    assert pipeline.expand_bbox([10, 10, 20, 20], 100, 100, 0.15) == [8.5, 8.5, 21.5, 21.5]
    assert pipeline.expand_bbox([0, 0, 5, 5], 100, 100, 0.5) == [0, 0, 7.5, 7.5]
    assert pipeline.expand_bbox([95, 95, 100, 100], 100, 100, 0.5) == [92.5, 92.5, 100, 100]


def test_run_pipeline_handles_no_proposals(monkeypatch):
    monkeypatch.setattr(pipeline, "generate_proposals", lambda image, **kw: [])
    monkeypatch.setattr(pipeline, "generate_depth", lambda image: np.zeros(image.shape[:2], dtype=np.float32))
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    result = pipeline.run_pipeline(image, classifier=MockGeometryClassifier())
    assert result["objects"] == []
    assert result["depth_map"] is not None


def test_run_pipeline_reports_missing_checkpoint_gracefully():
    def boom(image, **kw):
        raise FileNotFoundError("ERROR: MobileSAM checkpoint not found.\nExpected path: /nowhere")

    orig = pipeline.generate_proposals
    pipeline.generate_proposals = boom
    try:
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        result = pipeline.run_pipeline(image, classifier=MockGeometryClassifier())
        assert result["objects"] == []
        assert "checkpoint not found" in result["error"]
    finally:
        pipeline.generate_proposals = orig


def test_run_pipeline_end_to_end_with_fake_stages():
    def fake_proposals(image, **kw):
        return [{"bbox": [5.0, 5.0, 15.0, 15.0], "score": 0.9}]

    def fake_depth(image):
        return np.ones(image.shape[:2], dtype=np.float32)

    orig_p, orig_d = pipeline.generate_proposals, pipeline.generate_depth
    pipeline.generate_proposals, pipeline.generate_depth = fake_proposals, fake_depth
    try:
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        result = pipeline.run_pipeline(image, classifier=MockGeometryClassifier())
        assert len(result["objects"]) == 1
        obj = result["objects"][0]
        assert obj["shape"] in {"Cuboid", "Cylindrical", "Flat", "Irregular"}
        assert 0.0 <= obj["confidence"] <= 1.0
        assert obj["rgb_crop"].shape[0] > 0 and obj["rgb_crop"].shape[1] > 0
    finally:
        pipeline.generate_proposals, pipeline.generate_depth = orig_p, orig_d


class _FakeMonkeypatch:
    def __init__(self):
        self._restores = []

    def setattr(self, obj, name, value):
        self._restores.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, value in reversed(self._restores):
            setattr(obj, name, value)


def _run(test_fn):
    mp = _FakeMonkeypatch()
    try:
        if "monkeypatch" in test_fn.__code__.co_varnames[: test_fn.__code__.co_argcount]:
            test_fn(mp)
        else:
            test_fn()
        print(f"  ok  {test_fn.__name__}")
    finally:
        mp.undo()


if __name__ == "__main__":
    for fn in [
        test_expand_bbox_pads_and_clamps,
        test_run_pipeline_handles_no_proposals,
        test_run_pipeline_reports_missing_checkpoint_gracefully,
        test_run_pipeline_end_to_end_with_fake_stages,
    ]:
        _run(fn)
    print("all pipeline self-checks passed")
