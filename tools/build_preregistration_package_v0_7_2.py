from __future__ import annotations

from pathlib import Path

import build_preregistration_package_v0_7_1 as patched

builder = patched.builder
builder.FILES["finalization"] = (
    builder.FREEZE / "confirmatory_pipeline_finalization_v0_1.md"
)


if __name__ == "__main__":
    raise SystemExit(builder.main())
