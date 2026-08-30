"""Time-aware reasoning.

Two separate ideas live here, and conflating them is the usual bug:

1. **Age projection.** An age recorded in 2019 is not the subject's age today.
   Elapsed time is added deterministically. What *is* uncertain is the original
   estimate, and that uncertainty grows for subjects who were children, because
   apparent-age estimates drift as a face matures. So the interval is shifted by
   the exact elapsed years and widened by an estimate-drift term.

2. **Attribute weight decay.** Some attributes stop being evidence as time
   passes. A scar is still a scar after seven years; a child's height is not.
   Each attribute gets a half-life, and minors decay faster on the physical
   attributes because they are still growing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

from app.core.uncertainty import Interval

DAYS_PER_YEAR = 365.2425

# Half-life in years: the elapsed time after which an attribute carries half the
# weight it had at intake. None means the attribute does not decay.
HALF_LIFE_YEARS: dict[str, float | None] = {
    "marks": None,        # scars, tattoos and birthmarks are stable
    "face": 14.0,         # bone structure persists; appearance drifts
    "age": None,          # projected forward exactly, so it does not decay
    "height": 6.0,        # dynamic, and dominated by growth in minors
    "build": 4.0,         # highly variable
    "appearance": 1.5,    # hair, weight, grooming
    "clothing": 0.25,     # effectively worthless within months
    "location": 3.0,      # people move
}

# Minors are still growing, so the physical attributes decay faster for them.
MINOR_DECAY_MULTIPLIER: dict[str, float] = {
    "face": 2.6,
    "height": 3.2,
    "build": 2.4,
    "appearance": 1.6,
}


def _as_date(value: date | datetime | None) -> date | None:
    if value is None:
        return None
    return value.date() if isinstance(value, datetime) else value


def years_between(start: date | datetime | None, end: date | datetime | None) -> float:
    a, b = _as_date(start), _as_date(end)
    if a is None or b is None:
        return 0.0
    return (b - a).days / DAYS_PER_YEAR


def estimate_drift(age_at_observation: float | None, elapsed_years: float) -> float:
    """Extra half-width, in years, to allow for drift in the original estimate.

    An adult described as "about 40" is still plausibly "about 47" seven years
    later with the same confidence. A child described as "about 8" could
    reasonably present as 14 to 16 at the same remove, so the interval has to
    open up or the true match gets filtered out on demographics.
    """
    if elapsed_years <= 0:
        return 0.0
    if age_at_observation is None:
        return 0.35 * elapsed_years
    if age_at_observation < 18:
        return 0.42 * elapsed_years          # growth + rapid facial change
    if age_at_observation < 30:
        return 0.18 * elapsed_years
    return 0.10 * elapsed_years


def project_age(
    age: Interval,
    observed_on: date | datetime | None,
    target: date | datetime | None = None,
) -> Interval:
    """Carry an age interval forward to ``target`` (default: today)."""
    if not age.known or observed_on is None:
        return age

    target = target or date.today()
    elapsed = years_between(observed_on, target)
    if elapsed <= 0:
        return age

    drift = estimate_drift(age.midpoint, elapsed)
    return age.shifted(elapsed).widened(drift)


# ---------------------------------------------------------------------------
# Stature references, for projecting a child's height across a long absence
# ---------------------------------------------------------------------------
# Median height in cm by age in years. 5–18 are the revised IAP 2015 charts for
# Indian children; 0–5 are the WHO child growth standards, which the IAP charts
# themselves defer to below 5. There is roughly a 1 cm seam at the join, which
# is immaterial here because only *differences* are used and the result is
# widened by several centimetres of uncertainty before it is compared.
#
# These are population medians, not predictions about a particular child. That
# is exactly why the projected interval is widened and the attribute's weight
# is reduced rather than trusted.
_MEDIAN_HEIGHT_CM: dict[str, dict[float, float]] = {
    "male": {
        0: 49.9, 1: 75.7, 2: 87.1, 3: 96.1, 4: 103.3,
        5: 108.9, 6: 114.8, 7: 120.7, 8: 126.4, 9: 131.8, 10: 137.2,
        11: 142.7, 12: 148.4, 13: 154.3, 14: 159.9, 15: 164.5,
        16: 168.1, 17: 171.0, 18: 173.6,
    },
    "female": {
        0: 49.1, 1: 74.0, 2: 85.7, 3: 95.1, 4: 102.7,
        5: 107.5, 6: 113.5, 7: 119.4, 8: 125.4, 9: 131.4, 10: 137.4,
        11: 143.3, 12: 148.4, 13: 152.2, 14: 154.7, 15: 156.1,
        16: 156.9, 17: 157.4, 18: 157.8,
    },
}

# Growth is finished for practical purposes past this age.
ADULT_HEIGHT_AGE = 18.0

# Half the spread between the sexes, used when sex is not recorded.
def _median_stature(age: float, sex: str | None) -> float:
    """Median height at ``age``, linearly interpolated between whole years."""
    age = max(0.0, min(ADULT_HEIGHT_AGE, age))
    key = (sex or "").strip().lower()
    if key in ("m", "male"):
        table = _MEDIAN_HEIGHT_CM["male"]
    elif key in ("f", "female"):
        table = _MEDIAN_HEIGHT_CM["female"]
    else:
        # Sex unrecorded: average the two curves rather than guessing one.
        male, female = _MEDIAN_HEIGHT_CM["male"], _MEDIAN_HEIGHT_CM["female"]
        table = {k: (male[k] + female[k]) / 2.0 for k in male}

    lower = int(math.floor(age))
    upper = min(int(math.ceil(age)), int(ADULT_HEIGHT_AGE))
    if lower == upper:
        return table[lower]
    fraction = age - lower
    return table[lower] + (table[upper] - table[lower]) * fraction


def expected_growth_cm(age_then: float | None, age_now: float | None, sex: str | None) -> float:
    """Median centimetres gained between two ages. Zero for adults."""
    if age_then is None or age_now is None or age_now <= age_then:
        return 0.0
    if age_then >= ADULT_HEIGHT_AGE:
        return 0.0
    return _median_stature(age_now, sex) - _median_stature(age_then, sex)


def project_height(
    height: Interval,
    age_at_observation: float | None,
    elapsed_years: float,
    sex: str | None = None,
) -> tuple[Interval, float]:
    """Carry a child's height forward across an absence. Returns (interval, cm added).

    A nine-year-old reported at 132 cm is not 132 cm seven years later, and
    comparing the recorded figure against a sixteen-year-old's measurement makes
    the correct match look like a contradiction — the single most damaging way
    to lose a long-running child case.

    So the median gain for that age band is added. The catch is that individual
    children vary enormously around the median, so the interval is also widened
    by a fraction of the growth applied: the further the projection reaches, the
    less it is allowed to claim. Combined with the faster weight decay in
    ``HALF_LIFE_YEARS``, a long projection contributes a wide, weakly-weighted
    interval — present as evidence, but never decisive.
    """
    if not height.known or elapsed_years <= 0 or age_at_observation is None:
        return height, 0.0
    if age_at_observation >= ADULT_HEIGHT_AGE:
        return height, 0.0

    growth = expected_growth_cm(
        age_at_observation, age_at_observation + elapsed_years, sex)
    if growth <= 0:
        return height, 0.0

    # Individual variation around a population median runs to roughly a third
    # of the gain over multi-year spans. Widening by that keeps the true value
    # inside the interval far more often than a point projection would.
    uncertainty = 0.35 * growth
    return height.shifted(growth).widened(uncertainty), growth


def decay_multiplier(attribute: str, elapsed_years: float, *, subject_was_minor: bool = False) -> float:
    """Weight multiplier in (0, 1] for ``attribute`` after ``elapsed_years``."""
    half_life = HALF_LIFE_YEARS.get(attribute)
    if half_life is None or elapsed_years <= 0:
        return 1.0
    if subject_was_minor:
        half_life = half_life / MINOR_DECAY_MULTIPLIER.get(attribute, 1.0)
    return float(math.pow(0.5, elapsed_years / max(half_life, 1e-6)))


@dataclass(frozen=True)
class TemporalContext:
    """Everything the scorer needs to know about time for one comparison."""

    elapsed_years: float
    subject_was_minor: bool
    plausibility: float | None

    def weight_for(self, attribute: str) -> float:
        return decay_multiplier(attribute, self.elapsed_years, subject_was_minor=self.subject_was_minor)


def temporal_plausibility(
    probe_last_seen: date | datetime | None,
    candidate_recorded: date | datetime | None,
    *,
    grace_days: float = 21.0,
    scale_years: float = 6.0,
) -> float | None:
    """Could the candidate record correspond to this case, on timing alone?

    A person cannot be recovered as unidentified meaningfully *before* they went
    missing, so records predating the disappearance are penalised — but only
    softly, and with a grace window, because reported "last seen" dates are
    frequently approximate and sometimes plain wrong.

    After the disappearance, plausibility decays slowly: a match seven years
    later is entirely ordinary in this domain, so the decay is gentle rather
    than a cutoff.
    """
    if probe_last_seen is None or candidate_recorded is None:
        return None

    delta_years = years_between(probe_last_seen, candidate_recorded)
    grace_years = grace_days / DAYS_PER_YEAR

    if delta_years < -grace_years:
        # Recorded before the person went missing.
        return float(math.exp((delta_years + grace_years) / 0.5))

    if delta_years < 0:
        return 0.9

    return float(0.55 + 0.45 * math.exp(-delta_years / scale_years))


def build_context(
    probe_last_seen: date | datetime | None,
    candidate_recorded: date | datetime | None,
    probe_age_at_report: float | None,
) -> TemporalContext:
    elapsed = max(0.0, years_between(probe_last_seen, candidate_recorded or date.today()))
    return TemporalContext(
        elapsed_years=elapsed,
        subject_was_minor=probe_age_at_report is not None and probe_age_at_report < 18,
        plausibility=temporal_plausibility(probe_last_seen, candidate_recorded),
    )
