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

    updated = _ORIGINAL_UPDATE_PREREGISTRATION(text)
    updated = updated.replace(
        "submitted and approved",
        "submitted, registered, and timestamped",
    )
    analysis_hash = builder.sha256(builder.FILES["analysis"])
    old_sentence = (
        "The production confirmatory-analysis entry point is "
        "`src/analysis/run_confirmatory_analysis_v0_4.py`."
    )
    new_sentence = (
        old_sentence
        + " Its SHA-256 is `"
        + analysis_hash
        + "`."
    )
    if old_sentence not in updated:
        raise RuntimeError("Could not locate generated v0.4 entry-point sentence")
    return updated.replace(old_sentence, new_sentence, 1)


builder.update_preregistration = update_preregistration


if __name__ == "__main__":
    raise SystemExit(builder.main())
