from __future__ import annotations

import json
import sys
from pathlib import Path

import run_confirmatory_analysis_v0_5 as v5

v4 = v5.v4
v3 = v5.v3
v2 = v5.v2
base = v5.base

SCRIPT_VERSION = "run_confirmatory_analysis_v0_6"
_ORIGINAL_V5_AUGMENT_METADATA = v5._augment_metadata


def _augment_metadata(
    output_dir: Path,
    *,
    args,
    started_utc: str,
    finished_utc: str,
) -> None:
    _ORIGINAL_V5_AUGMENT_METADATA(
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
    dependency_v0_5 = Path(v5.__file__).resolve()
    dependency_v0_4 = Path(v4.__file__).resolve()
    dependency_v0_3 = Path(v3.__file__).resolve()
    dependency_v0_2 = Path(v2.__file__).resolve()

    metadata["script_version"] = SCRIPT_VERSION
    metadata["implementation_script_path"] = str(implementation_path)
    metadata["implementation_script_sha256"] = base.sha256_file(
        implementation_path
    )
    metadata["runtime_dependency_v0_5_path"] = str(dependency_v0_5)
    metadata["runtime_dependency_v0_5_sha256"] = base.sha256_file(
        dependency_v0_5
    )
    metadata["runtime_dependency_v0_4_path"] = str(dependency_v0_4)
    metadata["runtime_dependency_v0_4_sha256"] = base.sha256_file(
        dependency_v0_4
    )
    metadata["runtime_dependency_v0_3_path"] = str(dependency_v0_3)
    metadata["runtime_dependency_v0_3_sha256"] = base.sha256_file(
        dependency_v0_3
    )
    metadata["runtime_dependency_v0_2_path"] = str(dependency_v0_2)
    metadata["runtime_dependency_v0_2_sha256"] = base.sha256_file(
        dependency_v0_2
    )

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _install_v0_6_patches() -> None:
    v5._install_v0_5_patches()
    v3._augment_metadata = _augment_metadata
    v2.SCRIPT_VERSION = SCRIPT_VERSION
    v3.SCRIPT_VERSION = SCRIPT_VERSION
    v4.SCRIPT_VERSION = SCRIPT_VERSION
    v5.SCRIPT_VERSION = SCRIPT_VERSION


def main() -> int:
    _install_v0_6_patches()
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
