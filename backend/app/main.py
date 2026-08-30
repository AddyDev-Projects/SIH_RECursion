"""CASE//INTEL API.

    uvicorn app.main:app --reload

Interactive docs at /docs. Start with GET /api/health — it reports which model
backends are actually live, so you know before a demo whether you are running
on real ArcFace weights and a Gemini key or on the local fallbacks.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import analytics, auth, cases, matching, vision as vision_api
from app.config import settings
from app.db.session import init_db

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)
log = logging.getLogger("caseintel")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    from app.core import semantic
    from app.services import face, gemini, vision

    log.info("database   : %s", "sqlite" if settings.is_sqlite else "postgresql")

    # A first officer account when the table is empty, so the app is reachable.
    from app.api.auth import ensure_seed_officer
    from app.db.session import SessionLocal
    with SessionLocal() as db:
        ensure_seed_officer(db)

    # Load the face model here, once, rather than on the first request that
    # needs it. Loading ArcFace takes seconds; paying that inside a request
    # makes the first upload of every deployment look like a hang, and paying
    # it repeatedly would be worse. The client is a module-level singleton, so
    # every later caller gets this same loaded instance.
    health = vision.get_client().warm()
    log.info("face model : %s%s  [device=%s, local-only]",
             health["backend"],
             "" if health["real_arcface"] else "  (fallback — NOT face recognition)",
             health["device"])
    if not health["real_arcface"]:
        log.warning("Face recognition is not active. Install it with: "
                    "pip install -r requirements-models.txt")

    log.info("semantic   : %s", semantic.backend_name())
    log.info("language   : %s", gemini.backend_name())
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "AI-assisted case intelligence for missing and unidentified person "
        "investigations.\n\n"
        "**The system ranks and explains; it never asserts an identification.** "
        "Every match response carries per-source evidence scores and the officer "
        "decision endpoints are the only way a case status changes."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cases.router)
app.include_router(cases.extract_router)
app.include_router(matching.router)
app.include_router(analytics.router)
app.include_router(auth.router)
app.include_router(vision_api.router)


@app.exception_handler(ValueError)
async def _value_error(_request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/", tags=["meta"])
def root():
    return {
        "name": settings.app_name,
        "version": settings.version,
        "docs": "/docs",
        "health": "/api/health",
        "notice": (
            "AI prioritisation — officer verification required. This service produces "
            "ranked investigative leads, not identifications."
        ),
    }
