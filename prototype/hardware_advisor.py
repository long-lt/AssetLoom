"""Backward-compatible re-export shim for AssetLoom Hardware Advisor.

Canonical production module now lives in `backend.hardware_advisor` so
production services (`backend/`, `workers/`) do not depend on `prototype/`.
"""
from __future__ import annotations

from backend.hardware_advisor import (
    HardwareProfile,
    ModelRecommendation,
    SUPPORTED_STYLES,
    main,
    probe_hardware,
    recommend_models,
    style_from_profile_id,
)

__all__ = [
    "HardwareProfile",
    "ModelRecommendation",
    "SUPPORTED_STYLES",
    "main",
    "probe_hardware",
    "recommend_models",
    "style_from_profile_id",
]

if __name__ == "__main__":
    raise SystemExit(main())
