"""Officer authentication.

Development-grade by intent, but the parts that exist must actually hold: a
password that is never stored recoverably, a token that cannot be forged, and
attribution that a user cannot type.
"""
import time

import pytest

from app.core.auth import (
    TokenClaims, hash_password, issue_token, read_token, verify_password,
)
from app.db.models import Officer

PASSWORD = "correct horse battery"


@pytest.fixture
def officer(db):
    from uuid import uuid4
    row = Officer(
        badge=f"TEST-{uuid4().hex[:8]}", name="A. Raghunathan", rank="Insp.",
        station="Bengaluru City", state="Karnataka", role="inspector",
        password_hash=hash_password(PASSWORD),
    )
    db.add(row)
    db.commit()
    return row


class TestPasswordStorage:
    def test_the_password_is_not_recoverable_from_the_hash(self):
        stored = hash_password(PASSWORD)
        assert PASSWORD not in stored
        assert stored.startswith("scrypt$")

    def test_the_same_password_hashes_differently_every_time(self):
        """Per-user salts: identical passwords must not produce identical rows."""
        assert hash_password(PASSWORD) != hash_password(PASSWORD)

    def test_the_right_password_verifies(self):
        assert verify_password(PASSWORD, hash_password(PASSWORD)) is True

    def test_the_wrong_password_does_not(self):
        stored = hash_password(PASSWORD)
        assert verify_password("correct horse battery staple", stored) is False
        assert verify_password("", stored) is False

    def test_malformed_stored_hashes_are_rejected_not_raised(self):
        for junk in (None, "", "plaintext", "scrypt$bad", "md5$1$2$3$aa$bb",
                     "scrypt$x$y$z$!!$!!"):
            assert verify_password(PASSWORD, junk) is False

    def test_short_passwords_are_refused_at_the_source(self):
        with pytest.raises(ValueError):
            hash_password("short")


class TestTokens:
    def test_a_valid_token_round_trips(self):
        token, expires = issue_token("id-1", "KA-INSP-4471", "inspector")
        claims = read_token(token)
        assert isinstance(claims, TokenClaims)
        assert (claims.officer_id, claims.badge, claims.role) == ("id-1", "KA-INSP-4471", "inspector")
        assert claims.expires_at == expires

    def test_a_tampered_payload_is_rejected(self):
        """The whole point of signing: claims cannot be edited in transit."""
        import base64, json
        token, _ = issue_token("id-1", "KA-INSP-4471", "inspector")
        _, _, signature = token.rpartition(".")
        forged = base64.urlsafe_b64encode(json.dumps({
            "sub": "id-1", "badge": "KA-INSP-4471", "role": "admin",
            "exp": 9999999999,
        }).encode()).decode().rstrip("=")
        assert read_token(f"{forged}.{signature}") is None

    def test_a_tampered_signature_is_rejected(self):
        token, _ = issue_token("id-1", "B", "inspector")
        payload, _, _ = token.rpartition(".")
        assert read_token(f"{payload}.AAAA") is None

    def test_an_expired_token_is_rejected(self):
        token, _ = issue_token("id-1", "B", "inspector", ttl_seconds=-1)
        assert read_token(token) is None

    def test_garbage_is_rejected_not_raised(self):
        for junk in (None, "", "no-dot", "a.b", "....", "x" * 500):
            assert read_token(junk) is None


class TestLoginEndpoint:
    def test_correct_credentials_return_a_token_and_the_account(self, client, officer):
        r = client.post("/api/auth/login",
                        json={"badge": officer.badge, "password": PASSWORD})
        assert r.status_code == 200
        body = r.json()
        assert body["token"]
        assert body["officer"]["display_name"] == "Insp. A. Raghunathan"
        assert body["officer"]["station"] == "Bengaluru City"

    def test_the_response_never_carries_the_hash(self, client, officer):
        body = client.post("/api/auth/login",
                           json={"badge": officer.badge, "password": PASSWORD}).json()
        assert "password_hash" not in body["officer"]
        assert "password" not in str(body["officer"])

    def test_a_wrong_password_is_rejected(self, client, officer):
        assert client.post("/api/auth/login",
                           json={"badge": officer.badge, "password": "wrong"}).status_code == 401

    def test_an_unknown_badge_gives_the_same_message(self, client, officer):
        """Telling an attacker which badge numbers exist is a free gift."""
        wrong_password = client.post(
            "/api/auth/login", json={"badge": officer.badge, "password": "wrong"})
        unknown_badge = client.post(
            "/api/auth/login", json={"badge": "NO-SUCH-BADGE", "password": "wrong"})
        assert wrong_password.status_code == unknown_badge.status_code == 401
        assert wrong_password.json()["detail"] == unknown_badge.json()["detail"]

    def test_a_disabled_account_cannot_sign_in(self, client, db, officer):
        officer.active = False
        db.commit()
        assert client.post("/api/auth/login",
                           json={"badge": officer.badge, "password": PASSWORD}).status_code == 401
        officer.active = True
        db.commit()

    def test_me_requires_a_token(self, client):
        assert client.get("/api/auth/me").status_code == 401

    def test_me_returns_the_signed_in_account(self, client, officer):
        token = client.post("/api/auth/login",
                            json={"badge": officer.badge, "password": PASSWORD}).json()["token"]
        r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 200
        assert r.json()["badge"] == officer.badge

    def test_login_is_recorded(self, client, db, officer):
        from sqlalchemy import select
        from app.db.models import AuditLog

        client.post("/api/auth/login", json={"badge": officer.badge, "password": PASSWORD})
        entries = db.scalars(
            select(AuditLog).where(AuditLog.action == "auth.login")).all()
        assert any(e.actor == officer.badge for e in entries)


@pytest.fixture
def case_pair(client):
    """A probe and a candidate, so a decision has something to attach to."""
    from uuid import uuid4
    tag = uuid4().hex[:8]
    probe = client.post("/api/cases", json={
        "case_number": f"AUTH-PROBE-{tag}", "case_type": "missing", "name": "Test Subject",
        "sex": "Female", "last_seen_at": "2026-03-14T19:40:00",
        "location_text": "Bengaluru, Karnataka", "state": "Karnataka",
    }).json()
    candidate = client.post("/api/cases", json={
        "case_number": f"AUTH-CAND-{tag}", "case_type": "unidentified",
        "sex": "Female", "last_seen_at": "2026-08-03T22:30:00",
        "location_text": "Chennai, Tamil Nadu", "state": "Tamil Nadu",
    }).json()
    return probe, candidate


class TestAttribution:
    def test_a_decision_is_attributed_to_the_signed_in_officer(self, client, officer, case_pair):
        """Not to a name typed into the form — anyone can type any name."""
        probe, candidate = case_pair
        token = client.post("/api/auth/login",
                            json={"badge": officer.badge, "password": PASSWORD}).json()["token"]

        r = client.post(
            f"/api/cases/{probe['id']}/verify",
            headers={"Authorization": f"Bearer {token}"},
            json={"candidate_case_id": candidate["id"], "decision": "more_evidence",
                  "officer": "Somebody Else Entirely", "note": "checking attribution"},
        )
        assert r.status_code == 201
        assert "Raghunathan" in r.json()["officer"]
        assert "Somebody Else Entirely" not in r.json()["officer"]

    def test_without_a_token_the_supplied_name_is_used(self, client, case_pair):
        """The service still runs open by default; attribution is then weaker."""
        probe, candidate = case_pair
        r = client.post(
            f"/api/cases/{probe['id']}/verify",
            json={"candidate_case_id": candidate["id"], "decision": "more_evidence",
                  "officer": "Insp. Unauthenticated"},
        )
        assert r.status_code == 201
        assert r.json()["officer"] == "Insp. Unauthenticated"
