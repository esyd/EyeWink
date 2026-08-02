from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))

import run_confirmatory_analysis_v0_5 as v5  # noqa: E402


def test_frozen_primary_gaze_requires_two_eyes() -> None:
    config = v5._verify_frozen_two_eye_configuration()
    assert config["frame_processing"]["primary_required_valid_eyes"] == 2


def test_gaze_dataset_requires_both_components_finite(monkeypatch) -> None:
    captured = {}

    def fake_build(source, definition):
        captured["rows"] = len(source)
        return source, {}

    monkeypatch.setattr(v5, "_ORIGINAL_BUILD_TEST_DATASET", fake_build)
    frame = pd.DataFrame(
        {
            "gaze_x_centered_frame_reference_all": [0.1, 0.2, np.nan],
            "gaze_y_centered_frame_reference_all": [0.3, np.nan, 0.4],
        }
    )
    definition = SimpleNamespace(outcome_family="gaze")
    v5.build_test_dataset(frame, definition)
    assert captured["rows"] == 1


def test_invalid_permutation_fallback_uses_saved_v2(monkeypatch) -> None:
    sentinel = object()

    def fallback(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(v5, "_ORIGINAL_V2_PERMUTATIONS", fallback)
    fit = SimpleNamespace(valid=False, coefficient=np.nan)
    result = v5.run_circular_shift_permutations(
        pd.DataFrame(),
        SimpleNamespace(),
        fit,
        np.random.default_rng(1),
        requested_valid_permutations=1,
        max_attempts=1,
    )
    assert result is sentinel


def test_zero_coefficient_loso_fallback_uses_saved_v2(monkeypatch) -> None:
    sentinel = object()

    def fallback(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(v5, "_ORIGINAL_V2_LOSO", fallback)
    fit = SimpleNamespace(valid=True, coefficient=0.0)
    result = v5.run_loso_robustness(
        pd.DataFrame(), SimpleNamespace(), fit
    )
    assert result is sentinel


def test_metadata_records_v0_5_provenance(tmp_path, monkeypatch) -> None:
    metadata_path = tmp_path / "confirmatory_analysis_metadata_v0_1.json"

    def previous(*args, **kwargs):
        metadata_path.write_text(
            json.dumps({"script_version": "old"}), encoding="utf-8"
        )

    monkeypatch.setattr(v5, "_ORIGINAL_V3_AUGMENT_METADATA", previous)
    v5._augment_metadata(
        tmp_path,
        args=SimpleNamespace(),
        started_utc="a",
        finished_utc="b",
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["script_version"] == "run_confirmatory_analysis_v0_5"
    assert metadata["implementation_script_path"].endswith(
        "run_confirmatory_analysis_v0_5.py"
    )
    assert metadata["primary_required_valid_eyes"] == 2
    assert metadata["primary_gaze_requires_both_components_finite"] is True
