from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.auth import optional_officer
from app.api.cases import ALLOWED_IMAGE_TYPES, MAX_IMAGE_BYTES
from app.services import vision

router = APIRouter(prefix="/api/vision", tags=["vision"])


@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    _officer=Depends(optional_officer),
):
    """Analyze an evidence image without attaching it to a case.

    This is for demo/debug quality testing on the Investigations page. It runs
    the same local VisionClient used by case-image uploads, may generate an
    embedding to prove the face path is available, and never returns that
    embedding or sends the image to a language/vision API.
    """
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"Unsupported image type {file.content_type}")

    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 12 MB")

    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Image could not be decoded")

    client = vision.get_client()
    quality = client.check_quality(image)
    embedding = client.get_embedding(image, quality=quality)
    health = client.health()

    return {
        "quality": quality.as_dict(),
        "face": {
            "detected": quality.face_count > 0,
            "count": quality.face_count,
            "box": quality.detail.get("face_box"),
        },
        "embedding": {
            "generated": embedding.ok,
            "model": embedding.model if embedding.ok else None,
        },
        "vision": {
            "backend": health["backend"],
            "real_arcface": health["real_arcface"],
            "device": health["device"],
            "local_only": health["local_only"],
            "threshold": health["calibration"]["threshold"],
            "reliability": health["calibration"]["reliability"],
        },
    }
