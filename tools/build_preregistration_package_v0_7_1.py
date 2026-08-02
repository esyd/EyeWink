from __future__ import annotations

import build_preregistration_package_v0_7 as builder

_ORIGINAL_UPDATE_PREREGISTRATION = builder.update_preregistration


def update_preregistration(text: str) -> str:
    old_entry = "run_confirmatory_analysis_v0_3.py"
    if old_entry not in text:
        text += (
            "\n\n### Frozen confirmatory analysis entry point\n\n"
            "The production confirmatory-analysis entry point is "
            "`src/analysis/run_confirmatory_analysis_v0_3.py`.\n"
        )
    return _ORIGINAL_UPDATE_PREREGISTRATION(text)


builder.update_preregistration = update_preregistration


if __name__ == "__main__":
    raise SystemExit(builder.main())
