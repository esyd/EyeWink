from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

import run_confirmatory_analysis_v0_3 as v3

v2 = v3.v2
base = v2.base

SCRIPT_VERSION = "run_confirmatory_analysis_v0_4"
EXPECTED_VALIDATOR_VERSION = (
    "validate_confirmatory_input_v0_3_automated"
)
EXPECTED_FINALIZATION_METHOD = (
    "automated_predictions_inherited_without_manual_review"
)

OSF_TEST_ID_BY_NAME = {
    "gaze_x_past_vs_present_general": 1,
    "gaze_y_past_vs_present_general": 2,
    "gaze_x_future_normative_vs_present_general": 3,
    "gaze_y_future_normative_vs_present_general": 4,
    "gaze_x_assumptions_recommendations_vs_real_events": 5,
    "gaze_y_assumptions_recommendations_vs_real_events": 6,
    "blink_count_past_vs_present_general": 7,
    "blink_count_future_normative_vs_present_general": 8,
    "blink_count_assumptions_recommendations_vs_real_events": 9,
}


def _osf_mapped_test_definitions():
    """Map machine IDs to OSF numbering without changing execution order.

    The original tuple order is retained so the frozen RNG stream is consumed
    in exactly the same test sequence as in v0.1-v0.3. Only the traceability
    identifier is replaced.
    """
    actual_names = {
        definition.test_name
        for definition in base.TEST_DEFINITIONS
    }
    missing = sorted(set(OSF_TEST_ID_BY_NAME) - actual_names)
    unexpected = sorted(actual_names - set(OSF_TEST_ID_BY_NAME))
    if missing or unexpected:
        raise base.AnalysisError(
            "Frozen test-definition mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    mapped = tuple(
        replace(
            definition,
            test_id=OSF_TEST_ID_BY_NAME[definition.test_name],
        )
        for definition in base.TEST_DEFINITIONS
    )
    mapped_ids = [definition.test_id for definition in mapped]
    if set(mapped_ids) != set(range(1, 10)) or len(mapped_ids) != 9:
        raise base.AnalysisError(
            "OSF test-ID mapping must contain each integer 1 through 9 once"
        )
    return mapped


def load_and_validate_production_report(
    report_path: Path,
    normalized_input_path: Path,
) -> dict[str, str]:
    if not report_path.is_file():
        raise base.AnalysisError(
            f"Validation report does not exist: {report_path}"
        )

    try:
        report_frame = pd.read_csv(
            report_path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
    except Exception as exc:
        raise base.AnalysisError(
            "Could not read validation report: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if report_frame.columns.tolist() != ["key", "value"]:
        raise base.AnalysisError(
            "Validation report must contain exactly: key, value"
        )
    if report_frame.empty:
        raise base.AnalysisError("Validation report is empty")
    if report_frame["key"].duplicated(keep=False).any():
        raise base.AnalysisError(
            "Validation report contains duplicate keys"
        )

    report = dict(
        zip(
            report_frame["key"].astype(str),
            report_frame["value"].astype(str),
            strict=True,
        )
    )
    required_keys = {
        "script_version",
        "validation_status",
        "mode",
        "normalized_output_path",
        "normalized_output_sha256",
        "manifest_sha256",
        "input_rows",
        "recording_count",
        "speaker_count",
        "duplicate_key_count",
        "needs_review_audit_count",
        "content_finalization_method",
    }
    missing = sorted(required_keys - set(report))
    if missing:
        raise base.AnalysisError(
            f"Validation report missing required keys: {missing}"
        )

    if report["script_version"] != EXPECTED_VALIDATOR_VERSION:
        raise base.AnalysisError(
            "Unexpected validation script version: "
            f"{report['script_version']}"
        )
    if report["validation_status"] != "PASS":
        raise base.AnalysisError("Validation report status is not PASS")
    if report["mode"] != "production":
        raise base.AnalysisError("Validation report mode is not production")
    if (
        report["content_finalization_method"]
        != EXPECTED_FINALIZATION_METHOD
    ):
        raise base.AnalysisError(
            "Unexpected content finalization method in validation report"
        )

    if (
        report["manifest_sha256"].strip().upper()
        != base.EXPECTED_MANIFEST_SHA256
    ):
        raise base.AnalysisError(
            "Validation report manifest SHA-256 does not match "
            "the frozen confirmatory manifest"
        )

    actual_input_hash = base.sha256_file(normalized_input_path).upper()
    if (
        actual_input_hash
        != report["normalized_output_sha256"].strip().upper()
    ):
        raise base.AnalysisError(
            "Analysis input SHA-256 does not match validated output"
        )

    try:
        input_rows = int(report["input_rows"])
        recording_count = int(report["recording_count"])
        speaker_count = int(report["speaker_count"])
        duplicate_key_count = int(report["duplicate_key_count"])
        needs_review_audit_count = int(
            report["needs_review_audit_count"]
        )
    except ValueError as exc:
        raise base.AnalysisError(
            "Validation report contains invalid integer summaries"
        ) from exc

    if input_rows <= 0:
        raise base.AnalysisError("Validated input must contain rows")
    if recording_count != base.EXPECTED_RECORDING_COUNT:
        raise base.AnalysisError(
            f"Validated recording count must equal "
            f"{base.EXPECTED_RECORDING_COUNT}"
        )
    if speaker_count != base.EXPECTED_SPEAKER_COUNT:
        raise base.AnalysisError(
            f"Validated speaker count must equal "
            f"{base.EXPECTED_SPEAKER_COUNT}"
        )
    if duplicate_key_count != 0:
        raise base.AnalysisError(
            "Validation report indicates duplicate keys"
        )
    if needs_review_audit_count < 0:
        raise base.AnalysisError(
            "needs_review_audit_count cannot be negative"
        )

    return report


def _install_v0_4_patches() -> None:
    base.TEST_DEFINITIONS = _osf_mapped_test_definitions()

    base.REQUIRED_INPUT_COLUMNS.update(
        {
            "gaze_valid_duration_sec_all",
            "valid_gaze_pct_all",
            "content_finalization_method",
            "content_finalization_script_version",
        }
    )
    base.load_and_validate_production_report = (
        load_and_validate_production_report
    )
    v2.SCRIPT_VERSION = SCRIPT_VERSION
    v3.SCRIPT_VERSION = SCRIPT_VERSION


def main() -> int:
    _install_v0_4_patches()
    return v3.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except base.AnalysisError as exc:
        print(f"ANALYSIS FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"ANALYSIS FAILED: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
