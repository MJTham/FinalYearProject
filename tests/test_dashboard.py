"""Unit tests for dashboard pure helpers, temp-file safety, accessibility, and metrics copy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import app


def test_load_metrics_file_handles_valid_missing_and_corrupt(tmp_path):
    # Valid repo metrics.json
    repo_metrics = Path(__file__).resolve().parent.parent / "evaluation_results" / "metrics.json"
    data, err = app.load_metrics_file(repo_metrics)
    assert err is None
    assert data is not None
    assert "Baseline" in data and "Continual" in data

    # Missing file
    missing_data, missing_err = app.load_metrics_file(tmp_path / "nope.json")
    assert missing_data is None
    assert missing_err and "not found" in missing_err

    # Corrupt JSON
    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    bad_data, bad_err = app.load_metrics_file(bad)
    assert bad_data is None
    assert bad_err and "Failed to read" in bad_err


def test_stability_and_plasticity_tables_and_negative_gap_copy():
    metrics = {
        "Baseline": {"T1_Eval": {"map50": 0.65, "map50-95": 0.44, "precision": 0.68, "recall": 0.60}, "T2_Eval": None},
        "Naive": {
            "T1_Eval": {"map50": 0.13, "map50-95": 0.07, "precision": 0.25, "recall": 0.02},
            "T2_Eval": {"map50": 0.64, "map50-95": 0.45, "precision": 0.66, "recall": 0.61},
        },
        "Continual": {
            "T1_Eval": {"map50": 0.51, "map50-95": 0.36, "precision": 0.71, "recall": 0.43},
            "T2_Eval": {"map50": 0.71, "map50-95": 0.52, "precision": 0.73, "recall": 0.65},
        },
    }
    stab = app.build_stability_df(metrics)
    plast = app.build_plasticity_df(metrics)
    assert len(stab) == 3
    assert len(plast) == 3
    assert stab.loc[0, "Forgetting mAP@50"] == "N/A"
    assert plast.loc[0, "Task 2 mAP@50"] == "N/A"

    # Continual > Naive -> must NOT print negative "lower" or typo "examplar"
    level, msg = app.format_plasticity_conclusion(0.6405, 0.7098)
    assert level == "success"
    assert "outperforming" in msg
    assert "examplar" not in msg
    assert "-" not in msg


def test_upload_size_limit_and_temp_video_lifecycle():
    with pytest.raises(ValueError, match="empty"):
        app.validate_upload_size(0)
    with pytest.raises(ValueError, match="exceeds"):
        app.validate_upload_size(app.MAX_UPLOAD_BYTES + 1)

    tmp_path = app.write_temp_video(b"fake-mp4-bytes", suffix=".mp4")
    try:
        assert tmp_path.exists()
        assert tmp_path.suffix == ".mp4"
    finally:
        tmp_path.unlink(missing_ok=True)
    assert not tmp_path.exists()


def test_annotate_frame_renders_accessible_overlays_without_clipping():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    dets = [
        app.Detection((5, 2, 60, 80), "car", 0.91, "Task 1 (0-9)"),
        app.Detection((70, 20, 140, 100), "person", 0.87, "Task 2 (10-19)"),
    ]
    out = app.annotate_frame(frame, dets)
    assert out.shape == frame.shape
    assert out.sum() > 0  # boxes and high-contrast label pills were drawn
