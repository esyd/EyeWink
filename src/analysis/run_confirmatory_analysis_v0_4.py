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


def _osf_ordered_test_definitions():
    by_name = {
        definition.test_name: definition
        for definition in base.TEST_DEFINITIONS
    }
    ordered_names = (
        "gaze_x_past_vs_present_general",
        "gaze_y_past_vs_present_general",
        "gaze_x_future_normative_vs_present_general",
        "gaze_y_future_normative_vs_present_general",
        "gaze_x_assumptions_recommendations_vs_real_events",
        "gaze_y_assumptions_recommendations_vs_real_events",
        "blink_count_past_vs_present_general",
        "blink_count_future_normative_vs_present_general",
        "blink_count_assumptions_recommendations_vs_real_events",
    )
    missing = sorted(set(ordered_names) - set(by_name))
    if missing:
        raise base.AnalysisError(
            f"Missing frozen test definitions: {missing}"
        )
    return tuple(
        replace(by_name[name], test_id=index)
        for index, name in enumerate(ordered_names, start=1)
    )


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
    definitions = _osf_ordered_test_definitions()
    base.TEST_DEFINITIONS = definitions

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
