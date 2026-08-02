from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import run_confirmatory_analysis_v0_4 as v4

v3 = v4.v3
v2 = v4.v2
base = v4.base

SCRIPT_VERSION = "run_confirmatory_analysis_v0_5"
OCULAR_CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "preregistration"
    / "freeze_v0_1"
    / "ocular_pipeline_config_frozen_v0_1.json"
)

_ORIGINAL_V2_PERMUTATIONS = v2.run_circular_shift_permutations
_ORIGINAL_V2_LOSO = v2.run_loso_robustness
_ORIGINAL_V3_PERMUTATIONS = v3.run_circular_shift_permutations
_ORIGINAL_V3_LOSO = v3.run_loso_robustness
_ORIGINAL_V3_AUGMENT_METADATA = v3._augment_metadata
_ORIGINAL_BUILD_TEST_DATASET = base.build_test_dataset


def _verify_frozen_two_eye_configuration() -> dict[str, object]:
    if not OCULAR_CONFIG_PATH.is_file():
        raise base.AnalysisError(
            f"Frozen ocular config not found: {OCULAR_CONFIG_PATH}"
        )
    try:
        config = json.loads(OCULAR_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise base.AnalysisError(
            f"Could not parse frozen ocular config: {type(exc).__name__}: {exc}"
        ) from exc

    frame_processing = config.get("frame_processing", {})
    required_eyes = frame_processing.get("primary_required_valid_eyes")
    combination = frame_processing.get("primary_eye_combination")
    if required_eyes != 2:
        raise base.AnalysisError(
            "Primary gaze requires exactly two valid eyes in frozen config"
        )
    if combination != (
        "arithmetic mean of left and right normalized coordinates when both eyes are valid"
    ):
        raise base.AnalysisError(
            "Unexpected primary eye-combination rule in frozen config"
        )
    return config


def run_circular_shift_permutations(
    data,
    definition,
    observed_fit,
    rng,
    *,
    requested_valid_permutations,
    max_attempts,
):
    if (
        not observed_fit.valid
        or not np.isfinite(observed_fit.coefficient)
    ):
        return _ORIGINAL_V2_PERMUTATIONS(
            data,
            definition,
            observed_fit,
            rng,
            requested_valid_permutations=requested_valid_permutations,
            max_attempts=max_attempts,
        )
    return _ORIGINAL_V3_PERMUTATIONS(
        data,
        definition,
        observed_fit,
        rng,
        requested_valid_permutations=requested_valid_permutations,
        max_attempts=max_attempts,
    )


def run_loso_robustness(data, definition, observed_fit):
    coefficient = float(observed_fit.coefficient)
    if (
        not observed_fit.valid
        or not np.isfinite(coefficient)
        or abs(coefficient) == 0.0
    ):
        return _ORIGINAL_V2_LOSO(data, definition, observed_fit)
    return _ORIGINAL_V3_LOSO(data, definition, observed_fit)


def build_test_dataset(source, definition):
    prepared = source
    if definition.outcome_family == "gaze":
        x = np.asarray(
            source["gaze_x_centered_frame_reference_all"],
            dtype=float,
        )
        y = np.asarray(
            source["gaze_y_centered_frame_reference_all"],
            dtype=float,
        )
        both_finite = np.isfinite(x) & np.isfinite(y)
        prepared = source.loc[both_finite].copy()
    return _ORIGINAL_BUILD_TEST_DATASET(prepared, definition)


def _augment_metadata(
    output_dir: Path,
    *,
    args,
    started_utc: str,
    finished_utc: str,
) -> None:
    _ORIGINAL_V3_AUGMENT_METADATA(
        output_dir,
        args=args,
        started_utc=started_utc,
        finished_utc=finished_utc,
    )
    metadata_path = output_dir / "confirmatory_analysis_metadata_v0_1.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise base.AnalysisError(
            f"Could not read analysis metadata JSON: {type(exc).__name__}: {exc}"
        ) from exc

    implementation_path = Path(__file__).resolve()
    metadata["script_version"] = SCRIPT_VERSION
    metadata["implementation_script_path"] = str(implementation_path)
    metadata["implementation_script_sha256"] = base.sha256_file(
        implementation_path
    )
    metadata["runtime_dependency_v0_4_path"] = str(
        Path(v4.__file__).resolve()
    )
    metadata["runtime_dependency_v0_4_sha256"] = base.sha256_file(
        Path(v4.__file__).resolve()
    )
    metadata["runtime_dependency_v0_3_path"] = str(
        Path(v3.__file__).resolve()
    )
    metadata["runtime_dependency_v0_3_sha256"] = base.sha256_file(
        Path(v3.__file__).resolve()
    )
    metadata["frozen_ocular_config_path"] = str(
        OCULAR_CONFIG_PATH.resolve()
    )
    metadata["frozen_ocular_config_sha256"] = base.sha256_file(
        OCULAR_CONFIG_PATH
    )
    metadata["primary_required_valid_eyes"] = 2
    metadata["primary_gaze_requires_both_components_finite"] = True

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _install_v0_5_patches() -> None:
    _verify_frozen_two_eye_configuration()
    v4._install_v0_4_patches()
    base.build_test_dataset = build_test_dataset
    v3.run_circular_shift_permutations = run_circular_shift_permutations
    v3.run_loso_robustness = run_loso_robustness
    v3._augment_metadata = _augment_metadata
    v2.SCRIPT_VERSION = SCRIPT_VERSION
    v3.SCRIPT_VERSION = SCRIPT_VERSION
    v4.SCRIPT_VERSION = SCRIPT_VERSION


def main() -> int:
    _install_v0_5_patches()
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
