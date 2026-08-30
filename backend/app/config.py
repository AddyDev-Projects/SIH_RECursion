"""Runtime configuration.

Everything degrades: no database URL falls back to SQLite, no Gemini key falls
back to local implementations, no InsightFace models fall back to a documented
image descriptor. The service starts and the pipeline returns computed results
in all of those cases — see app/services/ for the adapters.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Absolute path, not ".env" — a relative env_file resolves against the current
    # working directory, so running `uvicorn app.main:app` from the repo root
    # instead of from backend/ would silently miss the file and fall back to
    # SQLite. Anchoring it to the package means the configured database is used
    # no matter where the server is started from.
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_prefix="CASEINTEL_", extra="ignore"
    )

    app_name: str = "CASE//INTEL API"
    version: str = "1.0.0"
    debug: bool = False

    # postgresql+psycopg://user:pass@host:5432/caseintel in production
    database_url: str = f"sqlite:///{BASE_DIR / 'caseintel.db'}"

    cors_origins: list[str] = [
        "http://localhost:5173", "http://localhost:4173",
        "http://127.0.0.1:5173", "http://127.0.0.1:4173",
    ]

    media_root: Path = BASE_DIR / "media"

    # --- Authentication -------------------------------------------------
    # Signing key for session tokens. MUST be set outside development: without
    # it a random key is generated per process, so every restart signs everyone
    # out. A hard-coded default would be worse than none — it would look like
    # security while being none.
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    auth_secret: str | None = None
    auth_token_ttl_seconds: int = 8 * 3600      # one shift
    auth_required: bool = False                 # true: reject unauthenticated reads too
    auth_seed_demo_officer: bool = True         # create a first login if none exists

    # --- Gemini ---------------------------------------------------------
    # Used for: structured extraction from free-text marks, text embeddings,
    # evidence narratives, and image quality / soft-attribute reads.
    # NOT used for face identification — Gemini has no face-embedding endpoint
    # and its policy prohibits identifying individuals from images.
    #
    # These two names are a *preference*, not a requirement. Google retires
    # model IDs faster than a hackathon project gets updated — text-embedding-004
    # was withdrawn and gemini-2.5-flash closed to new keys while this was being
    # written — so the provider asks the key which models it can actually reach
    # and picks the closest match. A stale name here costs nothing.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.6-flash"
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # 20s was too tight: Gemini 3.x flash defaults to high reasoning effort and
    # a structured extraction routinely ran past it on a domestic connection.
    # Extraction now asks for minimal thinking, but the ceiling stays generous —
    # a slow answer is still an answer, and the fallback costs a whole request.
    gemini_timeout_s: float = 45.0

    # Embedding width. gemini-embedding-001 returns 3072 by default and supports
    # Matryoshka truncation; 768 keeps stored vectors a quarter the size at
    # negligible quality cost. Vectors from different models are never compared,
    # so changing this is safe — it makes old vectors unusable, not wrong.
    gemini_embed_dim: int = 768

    # Set true to pin the names above exactly and fail rather than substitute.
    gemini_pin_models: bool = False

    # --- Face recognition ----------------------------------------------
    # InsightFace ArcFace ("buffalo_l" bundles a ResNet-100 trained with the
    # additive angular margin loss). Falls back to a local descriptor when the
    # package or model files are absent.
    face_model_pack: str = "buffalo_l"
    face_model_root: Path = BASE_DIR / "models"
    face_embedding_dim: int = 512

    # Inference device. "auto" uses CUDA when onnxruntime-gpu is installed and a
    # device is visible, otherwise CPU. "cpu" or "cuda" force one.
    face_device: str = "auto"
    face_det_size: int = 640              # detector input, square; 320 is faster

    # --- Face quality gates ---------------------------------------------
    # Every one of these is a threshold rather than a literal buried in code,
    # because the right value depends on the imagery a deployment actually
    # receives. A CCTV-fed index and a passport-photo index do not share a
    # sensible blur floor.
    face_min_image_side_px: int = 160     # smaller frames cannot carry a usable face
    face_min_box_side_px: int = 64        # face smaller than this is guesswork
    face_min_sharpness: float = 0.22      # normalised, see core/quality.py
    face_min_brightness: float = 40.0     # mean luminance, 0-255
    face_max_brightness: float = 215.0
    face_max_yaw_deg: float = 35.0        # pose limits, when the detector reports pose
    face_max_pitch_deg: float = 30.0
    face_min_quality: float = 0.35        # below this an image is not usable for identity
    face_multiple_faces_usable: bool = False   # a group photo identifies nobody

    # --- Face matching --------------------------------------------------
    # Cosine similarity marking the midpoint of the evidence curve.
    #
    # 0.36 sits in the middle of the 0.30–0.45 range InsightFace reports for its
    # recognition packs at a false-match rate of 1e-4 to 1e-5, and toward the
    # conservative end of it. The asymmetry of the error matters here: a false
    # match sends officers to the wrong family, so this is deliberately not
    # tuned for recall.
    #
    # It is a starting point, not a measurement. InsightFace's own guidance is
    # to derive the threshold from the impostor distribution of the population
    # you actually serve and to recompute it whenever the model or the data
    # changes — scripts/calibrate_face.py does exactly that.
    face_match_threshold: float = 0.36
    face_target_fmr: float = 1e-4         # used by calibrate_face.py to pick a threshold
    face_quality_floor: float = 0.15      # quality can dampen face weight to this, never zero

    # The quality score a genuinely good probe photograph earns — the point at
    # which facial evidence is allowed to count for its full weight.
    #
    # quality_score is an index, not a probability, and its components trade off
    # against each other: upscaling raises the resolution term while lowering
    # sharpness, and the exposure term only approaches 1.0 for an image whose
    # mean luminance sits exactly at mid-grey. Measured over tight, sharp,
    # well-exposed portraits it tops out around 0.78. Treating 1.0 as the target
    # therefore taxed every comparison — a photograph compared against *itself*
    # scored 0.69 of the available facial evidence and could never do better.
    #
    # Quality is normalised against the span from face_min_quality to this value
    # before it caps a score or a weight, so a good photograph counts fully and
    # a barely-usable one counts for almost nothing.
    face_quality_reference: float = 0.75

    # --- Matching -------------------------------------------------------
    hard_search_geo_degrees: float = 14.0   # bounding-box prefilter, ~1500 km
    max_candidates_returned: int = 12
    min_confidence_returned: float = 0.30

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.media_root.mkdir(parents=True, exist_ok=True)
    return s


settings = get_settings()
