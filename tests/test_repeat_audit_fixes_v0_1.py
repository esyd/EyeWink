from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "analysis"))

import run_confirmatory_analysis_v0_6 as v6  # noqa: E402


def test_v0_6_entry_point_and_dependency_chain() -> None:
    assert v6.SCRIPT_VERSION == "run_confirmatory_analysis_v0_6"
    assert Path(v6.v5.__file__).name == "run_confirmatory_analysis_v0_5.py"
    assert Path(v6.v4.__file__).name == "run_confirmatory_analysis_v0_4.py"
    assert Path(v6.v3.__file__).name == "run_confirmatory_analysis_v0_3.py"
    assert Path(v6.v2.__file__).name == "run_confirmatory_analysis_v0_2.py"


def test_v0_6_installs_complete_metadata_augmenter() -> None:
    original = v6.v3._augment_metadata
    try:
        v6._install_v0_6_patches()
        assert v6.v3._augment_metadata is v6._augment_metadata
    finally:
        v6.v3._augment_metadata = original


def test_v0_6_metadata_fields_cover_v0_2_through_v0_5() -> None:
    source = Path(v6.__file__).read_text(encoding="utf-8")
    for version in ("v0_2", "v0_3", "v0_4", "v0_5"):
        assert f"runtime_dependency_{version}_path" in source
        assert f"runtime_dependency_{version}_sha256" in source
