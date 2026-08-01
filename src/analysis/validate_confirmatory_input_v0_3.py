from __future__ import annotations

import pandas as pd

import validate_confirmatory_input_v0_2 as v2

SCRIPT_VERSION = "validate_confirmatory_input_v0_3_automated"
EXPECTED_FINALIZATION_METHOD = (
    "automated_prediction_inherited_without_manual_review"
)
EXPECTED_FINALIZER_VERSION = "v0.2-automated"

_ORIGINAL_VALIDATE_AUTOMATED_INHERITANCE = (
    v2.validate_automated_inheritance
)


def validate_automated_inheritance(frame: pd.DataFrame) -> None:
    _ORIGINAL_VALIDATE_AUTOMATED_INHERITANCE(frame)

    required = {
        "content_finalization_method",
        "content_finalization_script_version",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise v2.ValidationError(
            "Input missing automated-finalization provenance columns: "
            f"{missing}"
        )

    methods = set(
        frame["content_finalization_method"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    versions = set(
        frame["content_finalization_script_version"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if methods != {EXPECTED_FINALIZATION_METHOD}:
        raise v2.ValidationError(
            "Unexpected content_finalization_method values: "
            f"{sorted(methods)}"
        )
    if versions != {EXPECTED_FINALIZER_VERSION}:
        raise v2.ValidationError(
            "Unexpected content_finalization_script_version values: "
            f"{sorted(versions)}"
        )


def main() -> int:
    v2.SCRIPT_VERSION = SCRIPT_VERSION
    v2.validate_automated_inheritance = validate_automated_inheritance
    return v2.main()


if __name__ == "__main__":
    raise SystemExit(main())
