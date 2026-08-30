"""Face embedding — a thin shim over ``VisionClient``.

The real implementation lives in ``app/services/vision.py``. This module remains
as the small, stable surface the pipeline and API already call, so the face
backend can be replaced without touching them.

Everything runs locally: detection, alignment, quality and embedding. No face
data of any kind is sent to an external service. Gemini is used in this project
for text and semantic work only, never for images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.services.vision import (
    ARCFACE_MODEL, CALIBRATION, FALLBACK_MODEL, get_client,
)

__all__ = [
    "ARCFACE_MODEL", "FALLBACK_MODEL", "CALIBRATION",
    "backend_name", "is_real_arcface", "calibration", "embed_image", "detect_face_box",
]


def backend_name() -> str:
    return get_client().provider.name


def is_real_arcface() -> bool:
    return get_client().provider.name == ARCFACE_MODEL


def calibration(model: str | None = None) -> dict:
    return get_client().calibration(model)


def embed_image(path: str | Path) -> tuple[list[float] | None, str, bool]:
    """Return (embedding, model_name, face_detected)."""
    result = get_client().get_embedding(path)
    return result.vector, result.model, result.face_detected


def detect_face_box(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest face box as (x, y, w, h), or None. Kept for callers that have
    a grayscale array rather than a path."""
    image = gray if gray.ndim == 3 else np.stack([gray] * 3, axis=-1)
    faces = get_client().provider.detect(image)
    if not faces:
        return None
    return max(faces, key=lambda f: f.area).box
