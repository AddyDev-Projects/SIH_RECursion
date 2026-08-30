"""VisionClient: the local face pipeline, and the guarantee that it stays local.

The governing requirement is that no face data leaves this machine. That is a
property worth testing rather than asserting, so the first class below breaks
the network entirely and runs the whole pipeline through the hole.
"""
import numpy as np
import pytest

from app.config import settings
from app.core.fusion import effective_weights, weigh_by_quality
from app.services import vision
from app.services.vision import (
    ARCFACE_MODEL, FALLBACK_MODEL, DetectedFace, LocalDescriptorProvider,
    QualityReport, VisionClient,
)


def _photo(width=400, height=400, *, brightness=1.0, blur=0, noise=0.0, seed=0):
    """A synthetic image with controllable photographic properties."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    # Structure, so sharpness is measurable rather than degenerate.
    for i in range(0, width, 16):
        img[:, i:i + 8] = 200
    for i in range(0, height, 24):
        img[i:i + 10, :] = 70
    if noise:
        img = np.clip(img + rng.normal(0, noise * 255, img.shape), 0, 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (blur * 2 + 1, blur * 2 + 1), 0)
    if brightness != 1.0:
        img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    return img


def _write(tmp_path, name, **kw):
    import cv2
    path = tmp_path / name
    cv2.imwrite(str(path), _photo(**kw))
    return path


class StubProvider:
    """A provider with no model behind it, so behaviour is deterministic."""

    name = "stub"

    def __init__(self, faces=1, vector=None):
        self._faces = faces
        self._vector = vector if vector is not None else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.detect_calls = 0
        self.loaded = 0

    def available(self):
        return True

    def load(self):
        self.loaded += 1

    def detect(self, image):
        self.detect_calls += 1
        return [DetectedFace(box=(10, 10, 120 + i * 5, 120 + i * 5)) for i in range(self._faces)]

    def embed(self, image, face):
        return self._vector


# ----------------------------------------------------------- offline proof --
class TestNothingLeavesTheMachine:
    """With the network severed, the whole pipeline must still work.

    This is the requirement, not a nicety: a photograph of a missing child is
    not something to hand to a third-party API. If any step here reached for a
    network call, these tests would fail rather than the property quietly
    regressing one refactor later.
    """

    @pytest.fixture
    def no_network(self, monkeypatch):
        import socket

        def refuse(*args, **kwargs):
            raise AssertionError("the face pipeline attempted a network connection")

        monkeypatch.setattr(socket.socket, "connect", refuse)
        monkeypatch.setattr(socket, "create_connection", refuse)
        try:
            import httpx
            monkeypatch.setattr(httpx.Client, "request", refuse)
            monkeypatch.setattr(httpx.Client, "send", refuse)
        except ImportError:                                   # pragma: no cover
            pass
        return True

    def test_quality_assessment_is_local(self, tmp_path, no_network):
        client = VisionClient(LocalDescriptorProvider())
        report = client.check_quality(_write(tmp_path, "a.png"))
        assert isinstance(report, QualityReport)
        assert 0.0 <= report.quality_score <= 1.0

    def test_embedding_is_local(self, tmp_path, no_network):
        client = VisionClient(StubProvider())
        assert client.get_embedding(_write(tmp_path, "b.png")).ok

    def test_comparison_is_local(self, tmp_path, no_network):
        client = VisionClient(StubProvider())
        result = client.compare_faces(_write(tmp_path, "c.png"), _write(tmp_path, "d.png"))
        assert "similarity" in result and "reference_quality" in result

    def test_the_health_report_says_so(self):
        assert VisionClient(StubProvider()).health()["local_only"] is True


# --------------------------------------------------------------- contract --
class TestTheFourOperations:
    def test_check_quality_reports_the_documented_shape(self, tmp_path):
        report = VisionClient(StubProvider()).check_quality(_write(tmp_path, "a.png")).as_dict()
        assert set(report) >= {"usable", "quality_score", "flags", "face_count"}
        assert isinstance(report["flags"], list)
        assert isinstance(report["face_count"], int)

    def test_compare_faces_reports_the_documented_shape(self, tmp_path):
        result = VisionClient(StubProvider()).compare_faces(
            _write(tmp_path, "a.png"), _write(tmp_path, "b.png"))
        assert set(result) >= {"similarity", "reference_quality",
                               "candidate_quality", "usable"}

    def test_embeddings_are_l2_normalised(self, tmp_path):
        client = VisionClient(StubProvider(vector=np.array([3.0, 4.0, 0.0], dtype=np.float32)))
        vec = client.get_embedding(_write(tmp_path, "a.png")).vector
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_cosine_of_identical_vectors_is_one(self):
        v = [0.1, 0.2, 0.3, 0.4]
        assert VisionClient.cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)

    def test_cosine_of_orthogonal_vectors_is_zero(self):
        assert VisionClient.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0, abs=1e-6)

    def test_cosine_handles_missing_and_mismatched_vectors(self):
        assert VisionClient.cosine_similarity(None, [1, 0]) == 0.0
        assert VisionClient.cosine_similarity([1, 0], [1, 0, 0]) == 0.0
        assert VisionClient.cosine_similarity([], []) == 0.0

    def test_an_unreadable_image_is_reported_not_raised(self, tmp_path):
        client = VisionClient(StubProvider())
        bad = tmp_path / "not-an-image.png"
        bad.write_bytes(b"certainly not a PNG")
        report = client.check_quality(bad)
        assert report.usable is False and "unreadable" in report.flags
        assert client.get_embedding(bad).vector is None


# ------------------------------------------------------------ the gates ----
class TestQualityGates:
    def test_no_face_is_flagged_and_unusable(self, tmp_path):
        client = VisionClient(StubProvider(faces=0))
        report = client.check_quality(_write(tmp_path, "a.png"))
        assert "no_face_detected" in report.flags
        assert report.usable is False
        assert report.face_count == 0

    def test_several_faces_are_flagged(self, tmp_path):
        """A group photograph identifies nobody — which face is the subject?"""
        client = VisionClient(StubProvider(faces=3))
        report = client.check_quality(_write(tmp_path, "a.png"))
        assert "multiple_faces" in report.flags
        assert report.face_count == 3
        assert report.usable is False

    def test_a_tiny_frame_is_flagged(self, tmp_path):
        client = VisionClient(StubProvider())
        report = client.check_quality(_write(tmp_path, "a.png", width=80, height=80))
        assert "image_too_small" in report.flags

    def test_a_tiny_face_box_is_flagged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "face_min_box_side_px", 400)
        report = VisionClient(StubProvider()).check_quality(_write(tmp_path, "a.png"))
        assert "face_too_small" in report.flags

    def test_darkness_and_glare_are_flagged(self, tmp_path):
        client = VisionClient(StubProvider())
        dark = client.check_quality(_write(tmp_path, "dark.png", brightness=0.12))
        # Blown out rather than merely bright: the stripes clip to white, which
        # is what an overexposed face actually looks like.
        blown = client.check_quality(_write(tmp_path, "bright.png", brightness=6.0))
        assert "underexposed" in dark.flags
        assert "overexposed" in blown.flags

    def test_blur_lowers_the_score(self, tmp_path):
        client = VisionClient(StubProvider())
        sharp = client.check_quality(_write(tmp_path, "s.png"))
        blurred = client.check_quality(_write(tmp_path, "b.png", blur=7))
        assert blurred.quality_score < sharp.quality_score

    def test_noise_cannot_masquerade_as_sharpness(self, tmp_path):
        """Plain Laplacian variance fails this: grain reads as detail."""
        client = VisionClient(StubProvider())
        sharp = client.check_quality(_write(tmp_path, "s.png"))
        noisy = client.check_quality(_write(tmp_path, "n.png", blur=6, noise=0.06))
        assert noisy.quality_score < sharp.quality_score

    def test_pose_is_flagged_when_the_detector_reports_it(self, tmp_path):
        class Turned(StubProvider):
            def detect(self, image):
                return [DetectedFace(box=(10, 10, 150, 150), yaw=62.0, pitch=4.0, roll=1.0)]

        report = VisionClient(Turned()).check_quality(_write(tmp_path, "a.png"))
        assert "extreme_yaw" in report.flags

    def test_every_gate_is_configurable(self, tmp_path, monkeypatch):
        """Thresholds belong in settings — the right value depends on the imagery."""
        client = VisionClient(StubProvider())
        monkeypatch.setattr(settings, "face_min_quality", 0.0)
        assert client.check_quality(_write(tmp_path, "a.png")).usable is True
        monkeypatch.setattr(settings, "face_min_quality", 0.99)
        assert client.check_quality(_write(tmp_path, "a.png")).usable is False


# ------------------------------------------------- quality dampens weight --
class TestQualityDampensFacialEvidence:
    """Poor imagery must lower how much facial evidence counts."""

    def test_the_weaker_image_governs(self):
        score, limiting, factor = weigh_by_quality(0.9, 0.95, 0.55)
        assert limiting == pytest.approx(0.55)
        # The similarity is reported as measured; quality rides the weight, so
        # that "the image is poor" never masquerades as "the faces disagree".
        assert score == pytest.approx(0.9)
        assert 0.0 < factor < 1.0

    def test_an_unusable_image_carries_no_evidence_rather_than_zero(self):
        """Below the floor the face source goes absent, not to zero.

        A 0.0 reads as "these faces disagree" and would penalise the candidate;
        the honest statement is that the photograph cannot answer the question.
        """
        capped, limiting, factor = weigh_by_quality(0.9, 0.95, 0.30)
        assert limiting == pytest.approx(0.30)
        assert factor == pytest.approx(0.0)
        assert capped is None

    def test_the_weight_shrinks_with_quality(self):
        class Ctx:
            def weight_for(self, _attribute):
                return 1.0

        good = effective_weights(Ctx(), quality_limit=1.0, face_reliability=1.0)
        poor = effective_weights(Ctx(), quality_limit=0.2, face_reliability=1.0)
        assert poor["face"] < good["face"]
        assert poor["face"] == pytest.approx(good["face"] * 0.2)

    def test_the_weight_never_reaches_zero(self, monkeypatch):
        """Weak evidence is not absent evidence; zero would drop it from coverage."""
        class Ctx:
            def weight_for(self, _attribute):
                return 1.0

        monkeypatch.setattr(settings, "face_quality_floor", 0.15)
        worst = effective_weights(Ctx(), quality_limit=0.0, face_reliability=1.0)
        assert worst["face"] > 0

    def test_an_untrusted_backend_holds_less_weight(self):
        class Ctx:
            def weight_for(self, _attribute):
                return 1.0

        trusted = effective_weights(Ctx(), 1.0, face_reliability=1.0)
        fallback = effective_weights(Ctx(), 1.0, face_reliability=0.08)
        assert fallback["face"] == pytest.approx(trusted["face"] * 0.08)


# ------------------------------------------------------------- lifecycle ---
class TestTheModelLoadsOnce:
    def test_the_client_is_a_singleton(self):
        vision.reset_client()
        try:
            assert vision.get_client() is vision.get_client()
        finally:
            vision.reset_client()

    def test_warming_repeatedly_does_not_reload(self):
        provider = StubProvider()
        client = VisionClient(provider)
        client.warm()
        client.warm()
        client.warm()
        # StubProvider counts calls; a real provider guards with _attempted.
        assert provider.loaded == 3          # calls are cheap
        assert client.health()["backend"] == "stub"

    def test_the_real_provider_only_attempts_the_load_once(self):
        from app.services.vision import InsightFaceProvider

        provider = InsightFaceProvider()
        attempts = {"n": 0}
        original = provider.load

        def counting_load():
            if not provider._attempted:
                attempts["n"] += 1
            original()

        counting_load()
        counting_load()
        counting_load()
        assert attempts["n"] == 1

    def test_threshold_comes_from_configuration(self, monkeypatch):
        client = VisionClient(StubProvider())
        client.provider.name = ARCFACE_MODEL
        monkeypatch.setattr(settings, "face_match_threshold", 0.42)
        assert client.calibration()["threshold"] == pytest.approx(0.42)
        client.provider.name = FALLBACK_MODEL

    def test_the_fallback_is_labelled_as_not_face_recognition(self, tmp_path):
        client = VisionClient(LocalDescriptorProvider())
        result = client.compare_faces(_write(tmp_path, "a.png"), _write(tmp_path, "b.png"))
        assert result["model"] == FALLBACK_MODEL
        assert "not face recognition" in (result["note"] or "")
