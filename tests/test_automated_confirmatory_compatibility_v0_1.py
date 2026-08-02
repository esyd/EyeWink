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


def test_osf_test_numbering_preserves_frozen_execution_order() -> None:
    original_names = [
        definition.test_name
        for definition in analysis.base.TEST_DEFINITIONS
    ]
    definitions = analysis._osf_mapped_test_definitions()

    assert [definition.test_name for definition in definitions] == original_names
    assert [definition.test_id for definition in definitions] == [
        1, 3, 5, 2, 4, 6, 7, 8, 9
    ]
    assert {
        definition.test_id for definition in definitions
    } == set(range(1, 10))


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
