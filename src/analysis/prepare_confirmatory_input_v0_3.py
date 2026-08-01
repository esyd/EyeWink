from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import prepare_confirmatory_input_v0_2 as v2

SCRIPT_VERSION = "prepare_confirmatory_input_v0_3"
EXPECTED_FINALIZATION_METHOD = (
    "automated_prediction_inherited_without_manual_review"
)
EXPECTED_FINALIZER_VERSION = "v0.2-automated"


def _preflight_coding_file(coding_path: Path) -> None:
    if not coding_path.is_file():
        raise FileNotFoundError(f"Coding file not found: {coding_path}")

    frame = pd.read_csv(coding_path, encoding="utf-8-sig")
    required = {
        "content_finalization_method",
        "content_finalization_script_version",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "Finalized coding source missing provenance columns: "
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
        raise ValueError(
            "Unexpected content_finalization_method values: "
            f"{sorted(methods)}"
        )
    if versions != {EXPECTED_FINALIZER_VERSION}:
        raise ValueError(
            "Unexpected content_finalization_script_version values: "
            f"{sorted(versions)}"
        )


def _parse_coding_path(argv: list[str]) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--coding", required=True)
    args, _ = parser.parse_known_args(argv)
    return Path(args.coding)


def main() -> int:
    coding_path = _parse_coding_path(sys.argv[1:])
    _preflight_coding_file(coding_path)

    for column in (
        "content_finalization_method",
        "content_finalization_script_version",
    ):
        if column not in v2.REQUIRED_CODING_COLUMNS:
            v2.REQUIRED_CODING_COLUMNS.append(column)
        if column not in v2.CODING_COLUMNS:
            v2.CODING_COLUMNS.append(column)

    return v2.main()


if __name__ == "__main__":
    raise SystemExit(main())
