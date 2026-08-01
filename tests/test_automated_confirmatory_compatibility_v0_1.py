from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "transcript"))

import finalize_content_codes_automated_v0_2 as finalizer  # noqa: E402
import run_confirmatory_analysis_v0_4 as analysis  # noqa: E402
import validate_confirmatory_input_v0_3 as validator  # noqa: E402


def test_osf_test_numbering_is_explicit_and_complete() -> None:
    definitions = analysis._osf_ordered_test_definitions()
    assert [definition.test_id for definition in definitions] == list(range(1, 10))
    assert [definition.test_name for definition in definitions] == [
        "gaze_x_past_vs_present_general",
        "gaze_y_past_vs_present_general",
        "gaze_x_future_normative_vs_present_general",
        "gaze_y_future_normative_vs_present_general",
        "gaze_x_assumptions_recommendations_vs_real_events",
        "gaze_y_assumptions_recommendations_vs_real_events",
        "blink_count_past_vs_present_general",
        "blink_count_future_normative_vs_present_general",
        "blink_count_assumptions_recommendations_vs_real_events",
    ]


def test_validator_accepts_nonzero_needs_review_as_audit_only() -> None:
    frame = pd.DataFrame(
        {
            "temporal_orientation_pred": ["past"],
            "temporal_orientation_final": ["past"],
            "modality_pred": ["real_events"],
            "modality_final": ["real_events"],
            "needs_review": [True],
            "content_finalization_method": [
                finalizer.FINALIZATION_METHOD
            ],
            "content_finalization_script_version": [
                finalizer.VERSION
            ],
        }
    )
    validator.validate_automated_inheritance(frame)


def test_validator_rejects_wrong_finalizer_provenance() -> None:
    frame = pd.DataFrame(
        {
            "temporal_orientation_pred": ["past"],
            "temporal_orientation_final": ["past"],
            "modality_pred": ["real_events"],
            "modality_final": ["real_events"],
            "needs_review": [False],
            "content_finalization_method": ["manual"],
            "content_finalization_script_version": ["unknown"],
        }
    )
    with pytest.raises(validator.v2.ValidationError):
        validator.validate_automated_inheritance(frame)


def test_finalizer_output_columns_are_protected() -> None:
    assert finalizer.OUTPUT_COLUMNS == {
        "temporal_orientation_final",
        "modality_final",
        "content_finalization_method",
        "content_finalization_script_version",
    }


def test_analysis_requires_v0_3_automated_validator() -> None:
    assert analysis.EXPECTED_VALIDATOR_VERSION == (
        "validate_confirmatory_input_v0_3_automated"
    )
