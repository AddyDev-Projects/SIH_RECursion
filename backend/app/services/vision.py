"""VisionClient — every face operation, entirely on this machine.

    client.check_quality(image)              -> is this photograph usable at all
    client.get_embedding(image)              -> 512-D L2-normalised vector
    client.cosine_similarity(a, b)           -> identity similarity in [-1, 1]
    client.compare_faces(image_a, image_b)   -> similarity plus both qualities

**No network call happens anywhere in this file, by design.** Face detection,
alignment, quality assessment, embedding and comparison all run locally against
pretrained open-source weights. A photograph of a missing child is not something
to hand to a third-party API, and an investigative tool that silently uploads
evidence to a vendor is one policy change away from being unusable.

The pipeline, in order:

    image
      -> local detection        (SCRFD via InsightFace, or Haar cascade)
      -> quality assessment     (resolution, box size, blur, exposure, pose)
      -> alignment              (five-point similarity transform to 112x112)
      -> ArcFace embedding      (ResNet-100, additive angular margin)
      -> L2 normalisation
      -> cosine similarity

``FaceProvider`` is the seam. Swapping ArcFace for another model means writing
one class with ``detect`` and ``embed``; nothing outside this module changes.

**Quality is reported separately from identity.** They answer different
questions — "can this image support a comparison" and "do these two faces look
like the same person" — and merging them into one number is how a blurred
non-match becomes a confident lead. ``compare_faces`` returns both.

Embeddings never leave the service: they are stored, and the API returns
similarity scores computed from them, never the vectors themselves.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from app.config import settings

log = logging.getLogger(__name__)

ARCFACE_MODEL = "insightface-arcface-buffalo_l"
FALLBACK_MODEL = "local-descriptor-v1"

# Per-backend calibration, measured by scripts/calibrate_face.py.
#
#   threshold   - cosine value at the midpoint of the evidence curve.
#   reliability - the share of the face weight this backend has earned, from its
#                 equal error rate as max(0, 1 - 2*EER).
#
# The fallback descriptor measures EER 0.47 / AUC 0.61 over 90 genuine and 870
# impostor pairs — barely above chance, which is what an unsupervised descriptor
# should score. Its reliability is therefore 0.08: facial similarity contributes
# almost nothing until real ArcFace weights are installed. Presenting a coin
# flip as biometric evidence is how an investigative tool sends officers to the
# wrong address.
# The ArcFace threshold here is a documented starting point rather than a
# measurement on this deployment's data — see settings.face_match_threshold and
# run scripts/calibrate_face.py against your own labelled images to replace it.
CALIBRATION: dict[str, dict[str, float]] = {
    ARCFACE_MODEL: {"threshold": 0.36, "reliability": 1.00, "eer": None},
    FALLBACK_MODEL: {"threshold": 0.70, "reliability": 0.08, "eer": 0.468},
}


def _threshold_for(model: str) -> float:
    """Configured threshold wins for the real backend; the fallback keeps its own."""
    if model == ARCFACE_MODEL:
        return float(settings.face_match_threshold)
    return CALIBRATION[FALLBACK_MODEL]["threshold"]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class DetectedFace:
    """One detection: box, landmarks, optional pose, and the aligned crop."""
    box: tuple[int, int, int, int]                  # x, y, w, h
    score: float = 1.0
    landmarks: np.ndarray | None = None             # 5x2, or None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    embedding: np.ndarray | None = None             # supplied by the provider

    @property
    def area(self) -> float:
        return float(self.box[2] * self.box[3])


@dataclass
class QualityReport:
    """Whether an image can support a facial comparison, and why not."""
    usable: bool
    quality_score: float
    flags: list[str] = field(default_factory=list)
    face_count: int = 0
    components: dict[str, float] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "usable": self.usable,
            "quality_score": round(self.quality_score, 4),
            "flags": self.flags,
            "face_count": self.face_count,
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "detail": self.detail,
        }


@dataclass
class EmbeddingResult:
    vector: list[float] | None
    model: str
    face_detected: bool
    quality: QualityReport | None = None

    @property
    def ok(self) -> bool:
        return bool(self.vector)


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------
@runtime_checkable
class FaceProvider(Protocol):
    """What VisionClient needs from a face backend. All local."""

    name: str

    def available(self) -> bool: ...
    def load(self) -> None: ...
    def detect(self, image: np.ndarray) -> list[DetectedFace]: ...
    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray | None: ...


# ---------------------------------------------------------------------------
# InsightFace / ArcFace — the intended backend
# ---------------------------------------------------------------------------
class InsightFaceProvider:
    """SCRFD detection + ArcFace (buffalo_l) embedding, run locally via ONNX.

    ``buffalo_l`` bundles an SCRFD-10GF detector and ``w600k_r50`` — a ResNet-50
    trained on WebFace600K with the additive angular margin loss, the same
    objective implemented in ``app/core/arcface.py``. InsightFace performs the
    five-point similarity alignment to 112x112 internally before the
    recognition pass and returns an already-L2-normalised 512-D embedding as
    ``normed_embedding``.
    """

    name = ARCFACE_MODEL

    def __init__(self) -> None:
        self._app = None
        self._attempted = False

    # -- lifecycle -------------------------------------------------------
    def _providers(self) -> list[str]:
        """ONNX Runtime execution providers, honouring the configured device."""
        want = (settings.face_device or "auto").strip().lower()
        try:
            import onnxruntime as ort
            available = set(ort.get_available_providers())
        except Exception:                                     # pragma: no cover
            available = set()

        cuda = [p for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
                if p in available]
        if want == "cpu":
            return ["CPUExecutionProvider"]
        if want == "cuda":
            if not cuda:
                log.warning("CASEINTEL_FACE_DEVICE=cuda but no CUDA execution provider is "
                            "available; install onnxruntime-gpu. Falling back to CPU.")
            return cuda + ["CPUExecutionProvider"]
        return cuda + ["CPUExecutionProvider"]                # auto

    def load(self) -> None:
        """Load the model once. Safe to call repeatedly; only the first works."""
        if self._attempted:
            return
        self._attempted = True
        try:
            from insightface.app import FaceAnalysis

            providers = self._providers()
            app = FaceAnalysis(
                name=settings.face_model_pack,
                root=str(settings.face_model_root),
                providers=providers,
            )
            # ctx_id selects the GPU ordinal; -1 means CPU.
            ctx = 0 if any("CUDA" in p or "Tensorrt" in p for p in providers[:1]) else -1
            det = int(settings.face_det_size)
            app.prepare(ctx_id=ctx, det_size=(det, det))
            self._app = app
            log.info("Face model loaded: %s (%s, det_size=%d)",
                     settings.face_model_pack, providers[0], det)
        except Exception as exc:
            log.warning("InsightFace unavailable (%s) — using %s. "
                        "Install with: pip install -r requirements-models.txt",
                        exc, FALLBACK_MODEL)
            self._app = None

    def available(self) -> bool:
        self.load()
        return self._app is not None

    # -- inference -------------------------------------------------------
    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        if not self.available():
            return []
        try:
            faces = self._app.get(image)
        except Exception as exc:                              # pragma: no cover
            log.warning("Face detection failed (%s)", exc)
            return []

        out: list[DetectedFace] = []
        for f in faces:
            x1, y1, x2, y2 = (int(v) for v in f.bbox)
            pose = getattr(f, "pose", None)          # (pitch, yaw, roll) degrees
            out.append(DetectedFace(
                box=(x1, y1, max(0, x2 - x1), max(0, y2 - y1)),
                score=float(getattr(f, "det_score", 1.0)),
                landmarks=np.asarray(getattr(f, "kps", None)) if getattr(f, "kps", None) is not None else None,
                pitch=float(pose[0]) if pose is not None else None,
                yaw=float(pose[1]) if pose is not None else None,
                roll=float(pose[2]) if pose is not None else None,
                embedding=(np.asarray(f.normed_embedding, dtype=np.float32)
                           if getattr(f, "normed_embedding", None) is not None else None),
            ))
        return out

    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray | None:
        # Detection already produced the aligned embedding, so this is free.
        return face.embedding


# ---------------------------------------------------------------------------
# Fallback — still local, but not face recognition
# ---------------------------------------------------------------------------
class LocalDescriptorProvider:
    """Haar detection plus a DCT + LBP descriptor over the face crop.

    Present so the whole pipeline runs before anyone installs a 280 MB model
    pack. It is a real descriptor — visually similar images do score higher —
    but it has no identity invariance to pose, age or lighting, and it is
    labelled accordingly everywhere it is used.
    """

    name = FALLBACK_MODEL

    def __init__(self) -> None:
        self._cascade: cv2.CascadeClassifier | None = None

    def load(self) -> None:
        if self._cascade is None:
            self._cascade = cv2.CascadeClassifier(
                str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            )

    def available(self) -> bool:
        return True

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        self.load()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        try:
            boxes = self._cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(32, 32))
        except Exception:                                     # pragma: no cover
            return []
        return [DetectedFace(box=tuple(int(v) for v in b)) for b in boxes]

    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray | None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        x, y, w, h = face.box
        pad = int(0.12 * max(w, h))
        y0, y1 = max(0, y - pad), min(gray.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(gray.shape[1], x + w + pad)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            crop = gray
        return _descriptor(crop, settings.face_embedding_dim)


def _lbp_histogram(patch: np.ndarray, grid: int = 4, bins: int = 16) -> np.ndarray:
    p = patch.astype(np.float32)
    h, w = p.shape
    codes = np.zeros((h - 2, w - 2), dtype=np.uint8)
    centre = p[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = p[1 + dy: h - 1 + dy, 1 + dx: w - 1 + dx]
        codes |= ((neighbour >= centre).astype(np.uint8) << bit)

    ch, cw = max(1, codes.shape[0] // grid), max(1, codes.shape[1] // grid)
    out: list[np.ndarray] = []
    for gy in range(grid):
        for gx in range(grid):
            block = codes[gy * ch:(gy + 1) * ch, gx * cw:(gx + 1) * cw]
            hist, _ = np.histogram(block, bins=bins, range=(0, 256))
            out.append(hist.astype(np.float32))
    return np.concatenate(out)


def _descriptor(gray: np.ndarray, dim: int) -> np.ndarray:
    patch = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.uint8)
    patch = cv2.equalizeHist(patch).astype(np.float32)

    dct = cv2.dct(patch / 255.0)[:16, :16].flatten()
    dct[0] = 0.0                                   # drop DC: that is brightness

    lbp = _lbp_histogram(patch)
    lbp = lbp / max(float(lbp.sum()), 1.0)

    vec = np.concatenate([dct, lbp]).astype(np.float32)
    if vec.size < dim:
        vec = np.pad(vec, (0, dim - vec.size))
    return _l2(vec[:dim])


def _l2(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


# ---------------------------------------------------------------------------
# Local quality measurement
# ---------------------------------------------------------------------------
QUALITY_WEIGHTS = {"sharpness": 0.34, "exposure": 0.18, "resolution": 0.24, "visibility": 0.24}


def _clamp01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))


def _sharpness(gray: np.ndarray) -> tuple[float, float, float]:
    """Blur estimate that sensor noise cannot fake.

    Plain Laplacian variance is the textbook metric and has a nasty failure
    mode: noise is high-frequency, so a blurred *noisy* image scores as sharper
    than a clean one. Low-light case photographs are exactly where both appear
    together, so the Laplacian is taken over a median-filtered copy and the
    residual the filter removed is scored separately as noise.
    """
    denoised = cv2.medianBlur(gray, 3)
    lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())
    noise_sigma = float((gray.astype(np.float32) - denoised.astype(np.float32)).std())

    sharp = _clamp01(math.log1p(lap_var) / math.log1p(500.0))
    noise_penalty = _clamp01(noise_sigma / 18.0)
    return _clamp01(sharp * (1.0 - 0.55 * noise_penalty)), lap_var, noise_sigma


def _exposure(gray: np.ndarray) -> tuple[float, float, float]:
    mean, std = float(gray.mean()), float(gray.std())
    balance = 1.0 - abs(mean - 128.0) / 128.0
    return _clamp01(0.6 * balance + 0.4 * _clamp01(std / 60.0)), mean, std


def _resolution(face_pixels: float) -> tuple[float, str]:
    # ArcFace is trained on 112x112 crops; below that, detail is being invented.
    side = math.sqrt(max(face_pixels, 1.0))
    score = _clamp01((side - 40.0) / (224.0 - 40.0))
    label = ("High" if side >= 180 else "Adequate" if side >= 112
             else "Low" if side >= 64 else "Very low")
    return score, label


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------
class VisionClient:
    """Local face pipeline. Construct once; the provider holds the model."""

    def __init__(self, provider: FaceProvider | None = None) -> None:
        if provider is None:
            arcface = InsightFaceProvider()
            provider = arcface if arcface.available() else LocalDescriptorProvider()
        self.provider = provider

    # -- lifecycle -------------------------------------------------------
    def warm(self) -> dict:
        """Load the model. Called once from the FastAPI lifespan."""
        self.provider.load()
        return self.health()

    def health(self) -> dict:
        return {
            "backend": self.provider.name,
            "real_arcface": self.provider.name == ARCFACE_MODEL,
            "device": settings.face_device,
            "calibration": self.calibration(),
            "local_only": True,
        }

    def calibration(self, model: str | None = None) -> dict:
        name = model or self.provider.name
        base = dict(CALIBRATION.get(name, CALIBRATION[FALLBACK_MODEL]))
        base["threshold"] = _threshold_for(name)
        return base

    # -- 1. quality ------------------------------------------------------
    def check_quality(self, image: str | Path | np.ndarray) -> QualityReport:
        """Can this photograph support a facial comparison, and if not, why not.

        Every check is local. ``flags`` names each failed gate so an officer is
        told what is wrong with the image rather than handed one opaque number.
        """
        img = _read(image)
        if img is None:
            return QualityReport(False, 0.0, ["unreadable"], 0)

        height, width = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        faces = self.provider.detect(img)
        flags: list[str] = []

        if width < settings.face_min_image_side_px or height < settings.face_min_image_side_px:
            flags.append("image_too_small")

        if not faces:
            flags.append("no_face_detected")
            region, face_pixels, visibility = gray, float(width * height) * 0.10, 0.0
            primary = None
        else:
            if len(faces) > 1 and not settings.face_multiple_faces_usable:
                # A group photograph identifies nobody: which face is the subject?
                flags.append("multiple_faces")
            primary = max(faces, key=lambda f: f.area)
            x, y, w, h = primary.box
            face_pixels = primary.area
            visibility = _clamp01(math.sqrt(face_pixels / float(width * height)) * 2.4)
            region = gray[max(0, y):y + h, max(0, x):x + w]
            if region.size == 0:
                region = gray
            if min(w, h) < settings.face_min_box_side_px:
                flags.append("face_too_small")

        sharp, lap_var, noise = _sharpness(region)
        expo, mean_lum, std_lum = _exposure(region)
        res, res_label = _resolution(face_pixels)

        if sharp < settings.face_min_sharpness:
            flags.append("blurred")
        if mean_lum < settings.face_min_brightness:
            flags.append("underexposed")
        elif mean_lum > settings.face_max_brightness:
            flags.append("overexposed")

        # Pose, when the detector reports it. A profile shot is a poor probe
        # even when it is perfectly sharp.
        if primary is not None:
            if primary.yaw is not None and abs(primary.yaw) > settings.face_max_yaw_deg:
                flags.append("extreme_yaw")
            if primary.pitch is not None and abs(primary.pitch) > settings.face_max_pitch_deg:
                flags.append("extreme_pitch")

        score = (QUALITY_WEIGHTS["sharpness"] * sharp
                 + QUALITY_WEIGHTS["exposure"] * expo
                 + QUALITY_WEIGHTS["resolution"] * res
                 + QUALITY_WEIGHTS["visibility"] * visibility)
        if primary is None:
            # The image may still carry marks or clothing evidence, but it
            # cannot support facial comparison.
            score *= 0.45
        score = _clamp01(score)

        blocking = {"unreadable", "no_face_detected", "multiple_faces",
                    "face_too_small", "image_too_small"}
        usable = not (blocking & set(flags)) and score >= settings.face_min_quality

        return QualityReport(
            usable=usable,
            quality_score=score,
            flags=flags,
            face_count=len(faces),
            components={"sharpness": sharp, "exposure": expo,
                        "resolution": res, "visibility": visibility},
            detail={
                "width": width, "height": height,
                "resolution_label": res_label,
                "blur_label": "Low" if sharp > 0.62 else "Moderate" if sharp > 0.35 else "High",
                "lighting_label": "Good" if expo > 0.66 else "Uneven" if expo > 0.4 else "Poor",
                "laplacian_variance": round(lap_var, 2),
                "noise_sigma": round(noise, 2),
                "mean_luminance": round(mean_lum, 2),
                "luminance_std": round(std_lum, 2),
                "face_box": list(primary.box) if primary else None,
                "yaw": primary.yaw if primary else None,
                "pitch": primary.pitch if primary else None,
                "roll": primary.roll if primary else None,
                "detector_score": round(primary.score, 4) if primary else None,
            },
        )

    # -- 2. embedding ----------------------------------------------------
    def get_embedding(self, image: str | Path | np.ndarray,
                      *, quality: QualityReport | None = None) -> EmbeddingResult:
        """Aligned, L2-normalised face embedding. Never raises."""
        img = _read(image)
        if img is None:
            return EmbeddingResult(None, self.provider.name, False, quality)

        try:
            faces = self.provider.detect(img)
        except Exception as exc:                              # pragma: no cover
            log.warning("Face detection failed (%s)", exc)
            return EmbeddingResult(None, self.provider.name, False, quality)

        if not faces:
            return EmbeddingResult(None, self.provider.name, False, quality)

        primary = max(faces, key=lambda f: f.area)
        try:
            vec = self.provider.embed(img, primary)
        except Exception as exc:                              # pragma: no cover
            log.warning("Face embedding failed (%s)", exc)
            return EmbeddingResult(None, self.provider.name, True, quality)

        if vec is None or not len(vec):
            return EmbeddingResult(None, self.provider.name, True, quality)

        return EmbeddingResult(_l2(np.asarray(vec, dtype=np.float32)).tolist(),
                               self.provider.name, True, quality)

    # -- 3. similarity ---------------------------------------------------
    @staticmethod
    def cosine_similarity(a, b) -> float:
        """Cosine of two embeddings, in [-1, 1]. Zero when either is missing."""
        if a is None or b is None:
            return 0.0
        va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        if va.size == 0 or vb.size == 0 or va.size != vb.size:
            return 0.0
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 1e-9 else 0.0

    def similarity_to_score(self, cosine: float, *, model: str | None = None) -> float:
        """Map a raw cosine onto [0, 1] around the backend's threshold.

        The curve is centred on the calibrated threshold so that "at the
        decision boundary" reads as 0.5 rather than as some arbitrary number.
        """
        threshold = self.calibration(model)["threshold"]
        span = max(1e-6, 1.0 - threshold)
        return _clamp01(0.5 + 0.5 * (cosine - threshold) / span)

    # -- 4. end to end ---------------------------------------------------
    def compare_faces(self, image_a: str | Path | np.ndarray,
                      image_b: str | Path | np.ndarray) -> dict:
        """Compare two photographs. Quality is reported beside identity, not folded in.

        ``usable`` answers "is this comparison worth anything", which is a
        different question from ``similarity``. A 0.9 similarity between two
        unusable images is not a 0.9 lead, and collapsing the two into one score
        is precisely how that mistake gets made.
        """
        qa = self.check_quality(image_a)
        qb = self.check_quality(image_b)

        ea = self.get_embedding(image_a, quality=qa)
        eb = self.get_embedding(image_b, quality=qb)

        cosine = self.cosine_similarity(ea.vector, eb.vector)
        limiting = min(qa.quality_score, qb.quality_score)

        return {
            "similarity": round(cosine, 4),
            "score": round(self.similarity_to_score(cosine), 4),
            "reference_quality": round(qa.quality_score, 4),
            "candidate_quality": round(qb.quality_score, 4),
            "limiting_quality": round(limiting, 4),
            "usable": bool(qa.usable and qb.usable and ea.ok and eb.ok),
            "model": self.provider.name,
            "threshold": self.calibration()["threshold"],
            "reference_flags": qa.flags,
            "candidate_flags": qb.flags,
            "note": (
                None if self.provider.name == ARCFACE_MODEL else
                "Running on a local image descriptor, not face recognition. "
                "Install requirements-models.txt for identity-grade comparison."
            ),
        }


def _read(image: str | Path | np.ndarray) -> np.ndarray | None:
    if isinstance(image, np.ndarray):
        return image
    img = cv2.imread(str(image), cv2.IMREAD_COLOR)
    return img


# ---------------------------------------------------------------------------
# One instance per process
# ---------------------------------------------------------------------------
_client: VisionClient | None = None


def get_client() -> VisionClient:
    """The shared client. The model is loaded on first construction only."""
    global _client
    if _client is None:
        _client = VisionClient()
    return _client


def reset_client() -> None:
    """Drop the cached client — used by tests that swap providers."""
    global _client
    _client = None
