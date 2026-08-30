"""Weighted evidence fusion.

Every stage produces a score in [0, 1] or ``None``. Fusion turns those into one
confidence number, and the design constraints are:

* A source that produced no evidence must not drag the score down. It is
  dropped from the weighted mean, not counted as zero.
* But a record that produced *almost no* evidence must not be able to reach a
  very high confidence either, or a single lucky attribute match on an empty
  record outranks a thoroughly corroborated one. So the mean is shrunk toward a
  neutral prior in proportion to how little of the total weight was covered.
* Facial evidence is weighted by image quality. A 0.97 cosine similarity
  computed from a blurred 80x80 crop is still 0.97 of similarity — it is simply
  not worth much, so quality scales how far the comparison counts rather than
  what it says. Quality that scales the *score* makes "the photograph is poor"
  indistinguishable from "the faces do not match", and a bad photograph is not
  evidence of a mismatch.
* Weight a source loses that way is charged against coverage, measured against
  what the source could have been worth. Otherwise dampening a weight does not
  lower the result at all: in a weighted mean, shrinking one source's weight
  simply lets the others speak louder.
* Weights decay with elapsed time (see temporal.py), so the mix rebalances
  itself on long-duration cases toward the attributes that survive.

The result carries its own explanation: per-source score, effective weight and
contribution, so the UI can show why a number came out the way it did rather
than asserting it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Base weights before temporal decay and quality weighting.
BASE_WEIGHTS: dict[str, float] = {
    "face": 0.34,
    "marks": 0.26,
    "demographic": 0.18,
    "time": 0.13,
    "location": 0.09,
}

# With zero coverage the score collapses to this; with full coverage it is the
# weighted mean untouched.
NEUTRAL_PRIOR = 0.0
MIN_SHRINK = 0.55


@dataclass
class SourceScore:
    name: str
    score: float | None
    weight: float
    note: str | None = None
    capacity: float | None = None

    @property
    def available(self) -> bool:
        return self.score is not None

    @property
    def budget(self) -> float:
        """The weight this source would have carried on pristine evidence.

        ``weight`` is what the source actually earns after quality and backend
        reliability have dampened it; ``capacity`` is what it was worth before
        that. The gap between them is evidence the case was *entitled* to and
        did not get, so it is charged against coverage rather than quietly
        handed to the other sources — see ``fuse``.
        """
        return self.weight if self.capacity is None else max(self.weight, self.capacity)


@dataclass
class Bonus:
    """Evidence that may only ever *raise* a score.

    Some fields corroborate when they agree and prove nothing when they do not.
    A name is the standard case: agreement is real support, disagreement is far
    more likely to be a spelling or an alias than a different person. Scoring
    such a field as an ordinary source would make its absence — the normal state
    for an unidentified record — reduce coverage and quietly penalise every
    candidate, which inverts the intent.

    So it is applied afterwards, against the remaining headroom, and it
    saturates: it can strengthen a case that is already supported, and it cannot
    manufacture one on its own.
    """

    name: str
    strength: float          # 0..1, how strongly the field agreed
    weight: float            # the most headroom this field may ever close
    note: str | None = None


@dataclass
class FusionResult:
    confidence: float
    coverage: float
    sources: dict[str, dict] = field(default_factory=dict)
    bonuses: dict[str, dict] = field(default_factory=dict)

    def as_percentages(self) -> dict[str, int]:
        return {
            name: round((d["score"] or 0.0) * 100)
            for name, d in self.sources.items()
            if d["score"] is not None
        }


def quality_factor(quality: float | None) -> float:
    """Normalise a raw quality index into the [0, 1] multiplier fusion needs.

    ``quality_score`` is an index, not a probability. Its components trade off
    against one another — upscaling a crop raises the resolution term while
    lowering sharpness — and the exposure term only nears 1.0 for an image
    sitting exactly at mid-grey. Measured across tight, sharp, well-exposed
    portraits it tops out around 0.78, and a merely decent photograph lands near
    0.69.

    Using that index directly as a multiplier therefore taxed every comparison
    ever made: a photograph compared against *itself* kept only 69% of the
    facial evidence, and no image could ever do better. So the index is
    rescaled against the span that actually distinguishes photographs — from
    the usability floor up to a good probe — instead of against a 1.0 that no
    real photograph reaches.
    """
    from app.config import settings

    if quality is None:
        return 1.0
    lo = max(0.0, min(1.0, settings.face_min_quality))
    hi = max(lo + 1e-6, min(1.0, settings.face_quality_reference))
    return max(0.0, min(1.0, (float(quality) - lo) / (hi - lo)))


def weigh_by_quality(
    face_score: float | None, quality_a: float | None, quality_b: float | None
) -> tuple[float | None, float, float]:
    """Decide how far the *lower* of the two image qualities may be trusted.

    The weaker image governs: a pristine probe compared against a poor candidate
    photograph yields evidence only as strong as the poor one supports.

    Quality scales how much the comparison *counts* — its weight, and through
    that its coverage — and deliberately does not scale the similarity score
    itself. Those answer different questions. Multiplying the score conflates
    "the imagery is poor" with "the faces do not match", which is how a perfect
    match on a mediocre photograph came to score *below* the same candidate with
    no photograph at all. A bad photograph is not evidence of a mismatch.

    Returns the score (unchanged, or None when the imagery cannot support any
    comparison), the raw limiting quality reported against the image, and the
    normalised factor applied to the weight.
    """
    if face_score is None:
        return None, 1.0, 1.0
    qualities = [q for q in (quality_a, quality_b) if q is not None]
    limiting = min(qualities) if qualities else 0.5
    limiting = max(0.0, min(1.0, limiting))
    factor = quality_factor(limiting)
    if factor <= 0.0:
        # At or below the usability floor the comparison carries no facial
        # evidence at all. Reporting 0.0 would read as "these faces disagree
        # completely" and penalise the candidate; the truth is that the
        # photograph cannot answer the question, which is an absent source.
        return None, limiting, 0.0
    return face_score, limiting, factor


# The old name, kept so nothing outside this module breaks on the rename.
apply_quality_cap = weigh_by_quality


def fuse(sources: list[SourceScore], bonuses: list[Bonus] | None = None) -> FusionResult:
    # Coverage is measured against what the evidence *could* have been worth
    # (budget), not against what it ended up being worth. This is the whole
    # reason dampening a weight has any effect at all: fuse takes a weighted
    # mean, and in a weighted mean, shrinking one source's weight does not
    # lower the result — it just lets the other sources speak louder. Before
    # this, degrading a photograph past a point made confidence go back *up*,
    # and the near-useless fallback face descriptor outscored real ArcFace on
    # identical evidence, because in both cases the weak face score was being
    # weighted out of the average instead of counted as missing evidence.
    total_weight = sum(s.budget for s in sources if s.budget > 0)
    if total_weight <= 0:
        return FusionResult(0.0, 0.0, {})

    available = [s for s in sources if s.available and s.weight > 0]
    covered_weight = sum(s.weight for s in available)
    coverage = min(1.0, covered_weight / total_weight) if total_weight else 0.0

    # Weight a source lost to poor imagery or an untrusted backend is treated
    # exactly like weight that was never there: excluded from the mean, and
    # charged against coverage. Dampened evidence therefore widens uncertainty
    # rather than counting as evidence *against* a candidate — the same rule the
    # module applies to an attribute nobody recorded.
    if covered_weight <= 0:
        weighted_mean = NEUTRAL_PRIOR
    else:
        weighted_mean = sum(s.score * s.weight for s in available) / covered_weight

    # Shrink toward the prior when little of the evidence budget was covered.
    shrink = MIN_SHRINK + (1.0 - MIN_SHRINK) * coverage
    confidence = NEUTRAL_PRIOR + (weighted_mean - NEUTRAL_PRIOR) * shrink

    detail = {
        s.name: {
            "score": s.score,
            "weight": round(s.weight, 4),
            "share": round(s.budget / total_weight, 4),
            "contribution": round((s.score or 0.0) * s.weight / covered_weight, 4) if covered_weight else 0.0,
            "available": s.available,
            "note": s.note,
        }
        for s in sources
    }

    confidence = max(0.0, min(1.0, confidence))

    # Bonuses close a fraction of the remaining headroom, so they cannot push a
    # weak case to certainty and cannot take a strong one past 1.0.
    applied: dict[str, dict] = {}
    for bonus in bonuses or []:
        strength = max(0.0, min(1.0, bonus.strength))
        gain = (1.0 - confidence) * bonus.weight * strength
        confidence += gain
        applied[bonus.name] = {
            "strength": round(strength, 4),
            "weight": bonus.weight,
            "gain": round(gain, 4),
            "note": bonus.note,
        }

    return FusionResult(
        confidence=max(0.0, min(1.0, confidence)),
        coverage=coverage,
        sources=detail,
        bonuses=applied,
    )


def capacity_weights(temporal_ctx) -> dict[str, float]:
    """Base weights after temporal decay only — before quality or backend trust.

    This is the evidence budget a comparison is entitled to. ``fuse`` measures
    coverage against it, so weight that quality or an untrusted backend takes
    away registers as evidence the case did not get.
    """
    weights = dict(BASE_WEIGHTS)
    for name in weights:
        weights[name] *= temporal_ctx.weight_for(name if name != "demographic" else "age")
    return weights


def effective_weights(
    temporal_ctx,
    quality_limit: float = 1.0,
    face_reliability: float = 1.0,
) -> dict[str, float]:
    """Base weights adjusted for elapsed time, image quality and backend trust.

    ``quality_limit`` is the *normalised* quality factor from
    ``weigh_by_quality``, not the raw quality index — the index tops out near
    0.78 on real photographs, so feeding it in directly taxed every comparison.

    ``face_reliability`` is the measured discriminative power of whichever face
    backend is actually loaded (see ``services.face.CALIBRATION``). Running on a
    fallback descriptor must not let facial similarity speak with the authority
    of a trained ArcFace model, so its weight shrinks accordingly.

    Both reductions bite because ``fuse`` measures coverage against
    ``capacity_weights`` — the weight given up here registers as evidence the
    comparison did not get, rather than being handed to the other sources.
    """
    from app.config import settings

    weights = capacity_weights(temporal_ctx)

    # A face nobody can make out should not hold a third of the evidence budget.
    # The floor stops the weight reaching exactly zero: a barely-usable image is
    # weak evidence, not absent evidence, and zero would drop the source out of
    # the mean entirely rather than register as thin. Imagery below the
    # usability floor is handled in weigh_by_quality, which reports no facial
    # score at all.
    floor = max(0.0, min(1.0, settings.face_quality_floor))
    weights["face"] *= max(floor, quality_limit) * max(0.0, min(1.0, face_reliability))
    return weights
