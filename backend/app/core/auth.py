"""Officer authentication.

Deliberately built from the standard library: scrypt for password hashing and
an HMAC-signed token for sessions. Adding a JWT dependency would buy nothing
here and one more thing to keep patched.

**What this is.** Password verification with a memory-hard KDF, per-user salts,
constant-time comparison, signed tokens carrying an expiry, and a role on each
account. Enough that credentials are not stored or compared naively and a token
cannot be forged without the secret.

**What this is not.** There is no refresh-token rotation, no revocation list, no
device binding, no rate limiting on the login endpoint, no audit of failed
attempts beyond the log, and no multi-factor step. A real police deployment
needs all of those and an identity provider it does not own. This is honest
development-grade authentication that stops the service being wide open — it is
not a security posture for handling live case data, and the README says so.

The signing secret must be set in production. When it is not, one is generated
per process and every restart invalidates outstanding sessions — inconvenient
by design, because a hard-coded default secret is the same as no signature.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass

from app.config import settings

log = logging.getLogger(__name__)

# scrypt parameters. n=2**14 with r=8 costs roughly 16 MB and ~50 ms per hash on
# a modern CPU — slow enough to make offline guessing expensive, fast enough
# that a login does not feel broken.
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LEN = 32

ROLES = ("inspector", "supervisor", "admin")


def _secret() -> bytes:
    configured = (settings.auth_secret or "").strip()
    if configured:
        return configured.encode()
    global _EPHEMERAL
    if _EPHEMERAL is None:
        _EPHEMERAL = secrets.token_bytes(32)
        log.warning(
            "CASEINTEL_AUTH_SECRET is not set. A random signing key was generated for "
            "this process, so every restart will sign users out. Set one before any "
            "deployment that matters."
        )
    return _EPHEMERAL


_EPHEMERAL: bytes | None = None


# ---------------------------------------------------------------- passwords --
def hash_password(password: str) -> str:
    """scrypt with a fresh 16-byte salt. Returns 'scrypt$n$r$p$salt$hash'."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N,
                            r=SCRYPT_R, p=SCRYPT_P, dklen=KEY_LEN)
    return "$".join([
        "scrypt", str(SCRYPT_N), str(SCRYPT_R), str(SCRYPT_P),
        base64.b64encode(salt).decode(), base64.b64encode(digest).decode(),
    ])


def verify_password(password: str, stored: str | None) -> bool:
    """Constant-time check. False for anything malformed, never an exception."""
    if not password or not stored:
        return False
    try:
        scheme, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt_b64),
            n=int(n), r=int(r), p=int(p), dklen=len(base64.b64decode(hash_b64)),
        )
    except (ValueError, TypeError, MemoryError):
        return False
    return hmac.compare_digest(digest, base64.b64decode(hash_b64))


# ------------------------------------------------------------------ tokens --
@dataclass(frozen=True)
class TokenClaims:
    officer_id: str
    badge: str
    role: str
    expires_at: int

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64u(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def issue_token(officer_id: str, badge: str, role: str,
                ttl_seconds: int | None = None) -> tuple[str, int]:
    """Signed session token. Returns (token, expiry as a unix timestamp)."""
    ttl = ttl_seconds if ttl_seconds is not None else settings.auth_token_ttl_seconds
    expires = int(time.time()) + int(ttl)
    payload = _b64u(json.dumps({
        "sub": officer_id, "badge": badge, "role": role, "exp": expires,
    }, separators=(",", ":")).encode())
    signature = _b64u(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{signature}", expires


def read_token(token: str | None) -> TokenClaims | None:
    """Verify and decode. Returns None for anything not both valid and current."""
    if not token or "." not in token:
        return None
    payload, _, signature = token.rpartition(".")
    expected = _b64u(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        data = json.loads(_unb64u(payload))
        claims = TokenClaims(
            officer_id=str(data["sub"]), badge=str(data["badge"]),
            role=str(data.get("role", "inspector")), expires_at=int(data["exp"]),
        )
    except (ValueError, KeyError, TypeError):
        return None
    return None if claims.expired else claims
