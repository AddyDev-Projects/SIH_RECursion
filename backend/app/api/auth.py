"""Officer sign-in.

Two endpoints and two dependencies:

    POST /api/auth/login    badge + password -> a signed session token
    GET  /api/auth/me       the account behind a token

    current_officer         the signed-in officer, or None
    require_officer         the signed-in officer, or 401

Actions that record a decision — verifying a candidate, answering an adaptive
question — attribute themselves to the signed-in officer rather than to a name
typed into a form. Attribution that a user can type is not attribution.

The service ships open by default so the demo runs without setup; set
``CASEINTEL_AUTH_REQUIRED=true`` to close it. Either way, writes are attributed
when a token is present.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.core.auth import ROLES, hash_password, issue_token, read_token, verify_password
from app.db.models import AuditLog, Officer
from app.db.session import get_db

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


# ------------------------------------------------------------------ schemas --
class LoginRequest(BaseModel):
    badge: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class OfficerOut(BaseModel):
    id: str
    badge: str
    name: str
    display_name: str
    rank: str | None = None
    station: str | None = None
    state: str | None = None
    role: str
    last_login_at: datetime | None = None

    @staticmethod
    def of(officer: Officer) -> "OfficerOut":
        return OfficerOut(
            id=officer.id, badge=officer.badge, name=officer.name,
            display_name=officer.display_name, rank=officer.rank,
            station=officer.station, state=officer.state, role=officer.role,
            last_login_at=officer.last_login_at,
        )


class LoginResponse(BaseModel):
    token: str
    expires_at: int
    officer: OfficerOut


# ------------------------------------------------------------- dependencies --
def current_officer(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> Officer | None:
    """The signed-in officer, or None. Never raises — use for optional identity."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    claims = read_token(token)
    if not claims:
        return None
    officer = db.get(Officer, claims.officer_id)
    if not officer or not officer.active:
        return None
    return officer


def require_officer(officer: Officer | None = Depends(current_officer)) -> Officer:
    """The signed-in officer, or 401."""
    if officer is None:
        raise HTTPException(401, "Sign in to continue")
    return officer


def optional_officer(officer: Officer | None = Depends(current_officer)) -> Officer | None:
    """Enforced only when CASEINTEL_AUTH_REQUIRED is set."""
    if officer is None and settings.auth_required:
        raise HTTPException(401, "Sign in to continue")
    return officer


# ----------------------------------------------------------------- endpoints --
@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    """Exchange a badge number and password for a session token.

    The failure message is identical whether the badge is unknown, the password
    is wrong or the account is disabled. Telling an attacker which badge numbers
    exist is a free gift, and the timing is evened out by hashing regardless.
    """
    officer = db.scalar(select(Officer).where(Officer.badge == payload.badge.strip()))

    # Hash even when the badge is unknown, so a missing account and a wrong
    # password take comparable time.
    stored = officer.password_hash if officer else (
        "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$" + "A" * 44)
    ok = verify_password(payload.password, stored)

    if not officer or not ok or not officer.active:
        log.warning("Failed sign-in for badge %r", payload.badge[:32])
        raise HTTPException(401, "Badge number or password is incorrect")

    officer.last_login_at = datetime.now(timezone.utc)
    db.add(AuditLog(actor=officer.badge, action="auth.login", entity="officer",
                    entity_id=officer.id, payload={"role": officer.role}))
    db.commit()
    db.refresh(officer)

    token, expires = issue_token(officer.id, officer.badge, officer.role)
    return LoginResponse(token=token, expires_at=expires, officer=OfficerOut.of(officer))


@router.get("/me", response_model=OfficerOut)
def me(officer: Officer = Depends(require_officer)):
    """Who the current token belongs to. Used to restore a session on reload."""
    return OfficerOut.of(officer)


@router.get("/status")
def status(officer: Officer | None = Depends(current_officer)):
    """Whether sign-in is required, and who is currently signed in."""
    return {
        "auth_required": settings.auth_required,
        "signed_in": officer is not None,
        "officer": OfficerOut.of(officer) if officer else None,
    }


# ---------------------------------------------------------------------------
def ensure_seed_officer(db: Session) -> None:
    """Create a first account when the table is empty, so the app is reachable.

    The credentials are printed once, at startup, and only in this situation.
    A fixed default password baked into a shipped product is a back door; this
    is a one-time bootstrap for an empty database, and the log tells the
    operator to change it.
    """
    if not settings.auth_seed_demo_officer:
        return
    if db.scalar(select(func.count()).select_from(Officer)):
        return

    import secrets
    password = secrets.token_urlsafe(12)
    officer = Officer(
        badge="KA-INSP-4471", name="A. Raghunathan", rank="Insp.",
        station="Bengaluru City", state="Karnataka",
        password_hash=hash_password(password), role="inspector",
    )
    db.add(officer)
    db.commit()

    log.warning(
        "No officer accounts existed, so one was created:\n"
        "    badge    : %s\n"
        "    password : %s\n"
        "  This is shown once. Change it, or create your own account with:\n"
        "    python scripts/create_officer.py --badge ... --name ...",
        officer.badge, password,
    )


__all__ = ["router", "current_officer", "require_officer", "optional_officer",
           "OfficerOut", "ensure_seed_officer", "ROLES"]
