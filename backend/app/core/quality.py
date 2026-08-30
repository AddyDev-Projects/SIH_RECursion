"""Image quality assessment — a thin shim over ``VisionClient.check_quality``.

Quality is not cosmetic here: it caps how much facial similarity is allowed to
influence a ranking (see ``fusion.apply_quality_cap``). The measurement itself
lives in ``app/services/vision.py`` alongside detection, because the two share
the face box and running them separately meant detecting twice.

Assessment is entirely local — resolution, face-box size, blur, exposure and
pose. No image is sent anywhere.
"""
from __future__ import annotations

from pathlib import Path

from app.services.vision import get_client


def assess(path: str | Path) -> dict:
    """Legacy-shaped quality report, for the callers that already consume it."""
    report = get_client().check_quality(path)

    if "unreadable" in report.flags:
        return {
            "quality_score": None, "error": "unreadable image",
            "face_detected": False, "face_visibility": None,
            "usable": False, "flags": report.flags, "face_count": 0,
        }

    detail = report.detail
    return {
        "quality_score": round(report.quality_score, 4),
        "usable": report.usable,
        "flags": report.flags,
        "face_count": report.face_count,
        "face_detected": report.face_count > 0,
        "face_visibility": round(report.components.get("visibility", 0.0), 4),
        "resolution_label": detail.get("resolution_label"),
        "blur_label": detail.get("blur_label"),
        "lighting_label": detail.get("lighting_label"),
        "width": detail.get("width"),
        "height": detail.get("height"),
        "components": {k: round(v, 4) for k, v in report.components.items()},
        "raw": {
            "laplacian_variance": detail.get("laplacian_variance"),
            "noise_sigma": detail.get("noise_sigma"),
            "mean_luminance": detail.get("mean_luminance"),
            "luminance_std": detail.get("luminance_std"),
            "face_box": detail.get("face_box"),
            "yaw": detail.get("yaw"),
            "pitch": detail.get("pitch"),
            "roll": detail.get("roll"),
        },
    }
