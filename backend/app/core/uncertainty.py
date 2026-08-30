"""The uncertainty primitive the whole matcher is built on.

Three states, and the third is the one that matters:

    EXACT    a single value       -> stored as a degenerate interval [v, v]
    RANGE    a bounded estimate   -> [lo, hi]
    UNKNOWN  not recorded         -> no interval at all

Comparing two intervals returns ``None`` when either side is unknown. ``None``
means "this source produced no evidence", which is different from 0.0, meaning
"this source produced evidence *against*". The fusion step drops ``None``
sources from the weighted average and reports the resulting coverage, so a
sparse record scores lower because it has less evidence behind it — never
because a blank field was silently treated as a mismatch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    EXACT = "exact"
    RANGE = "range"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Interval:
    """A closed interval [lo, hi], or the unknown interval."""

    lo: float | None = None
    hi: float | None = None
    mode: Mode = Mode.UNKNOWN

    # ---------------------------------------------------------------- build
    @staticmethod
    def exact(value: float | None) -> "Interval":
        if value is None:
            return Interval.unknown()
        return Interval(float(value), float(value), Mode.EXACT)

    @staticmethod
    def range(lo: float | None, hi: float | None) -> "Interval":
        if lo is None and hi is None:
            return Interval.unknown()
        if lo is None or hi is None:                 # half-open: treat as exact
            v = lo if lo is not None else hi
            return Interval.exact(v)
        lo, hi = float(lo), float(hi)
        if hi < lo:
            lo, hi = hi, lo
        return Interval(lo, hi, Mode.EXACT if lo == hi else Mode.RANGE)

    @staticmethod
    def unknown() -> "Interval":
        return Interval(None, None, Mode.UNKNOWN)

    @staticmethod
    def from_record(mode: str | None, lo: float | None, hi: float | None) -> "Interval":
        if mode == Mode.UNKNOWN or (lo is None and hi is None):
            return Interval.unknown()
        if mode == Mode.EXACT:
            return Interval.exact(lo if lo is not None else hi)
        return Interval.range(lo, hi)

    # ----------------------------------------------------------- inspection
    @property
    def known(self) -> bool:
        return self.mode is not Mode.UNKNOWN and self.lo is not None and self.hi is not None

    @property
    def width(self) -> float:
        return 0.0 if not self.known else self.hi - self.lo

    @property
    def midpoint(self) -> float | None:
        return None if not self.known else (self.lo + self.hi) / 2.0

    def widened(self, by: float) -> "Interval":
        if not self.known:
            return self
        return Interval(self.lo - by, self.hi + by, Mode.RANGE if by > 0 else self.mode)

    def shifted(self, by: float) -> "Interval":
        if not self.known:
            return self
        return Interval(self.lo + by, self.hi + by, self.mode)

    def to_dict(self) -> dict:
        return {"mode": self.mode.value, "lo": self.lo, "hi": self.hi}

    def __str__(self) -> str:
        if not self.known:
            return "unknown"
        lo, hi = round(self.lo, 1), round(self.hi, 1)
        return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"


def overlaps(a: Interval, b: Interval) -> bool:
    """Cheap boolean used by the hard-search stage. Unknown never excludes."""
    if not a.known or not b.known:
        return True
    return a.lo <= b.hi and b.lo <= a.hi


# A containment relationship scores at least this. See ``compare``.
SUBSET_FLOOR = 0.80


def compare(
    a: Interval,
    b: Interval,
    *,
    decay: float,
    neutral_gap: float = 0.0,
    subset_floor: float = SUBSET_FLOOR,
) -> float | None:
    """Score how compatible two intervals are, in **[-1, 1]**, or None if unknown.

    The scale is signed, and the sign is the point:

        +1   the intervals agree as strongly as intervals can
         0   neither support nor contradiction — learned nothing here
        -1   the intervals are far enough apart to be evidence *against*

    ``None`` still means "not recorded", which is different again: fusion drops
    it and reports lower coverage, rather than counting it as a zero.

    Four cases, in the order they are tested:

    **One interval contains the other** — scores ``subset_floor`` and above. An
    exact age of 25 against a candidate recorded as 23–27 is *consistent*: there
    is no contradiction anywhere in the pair. Intersection over Union rates that
    at 0.25, which is badly wrong — it penalises a record for the width of the
    interval the *other* party chose, so precise reporting is punished by
    whichever record happens to be vaguer. Containment therefore earns a solid
    positive, rising toward 1.0 as the two widths converge.

    **Partial overlap** — Intersection over Union. Two intervals that genuinely
    constrain each other score higher than two vague ones that happen to touch.

    **Disjoint by less than ``neutral_gap``** — exactly zero. Estimates are
    wrong by a year all the time; a near miss is not evidence of anything, in
    either direction, and pretending otherwise manufactures signal.

    **Disjoint by more** — negative, proportional to the excess gap and reaching
    -1 at ``decay`` beyond the neutral band. This is the only place the matcher
    produces evidence against a candidate from an interval, and it is
    deliberately gradual: a hard cut here is how a real match gets discarded
    because somebody guessed an age badly.
    """
    if not a.known or not b.known:
        return None

    inter = min(a.hi, b.hi) - max(a.lo, b.lo)

    if inter >= 0:
        span_a, span_b = a.width, b.width
        union = max(a.hi, b.hi) - min(a.lo, b.lo)

        contained = (a.lo >= b.lo and a.hi <= b.hi) or (b.lo >= a.lo and b.hi <= a.hi)
        if contained:
            # Reward agreement, then reward precision on top: identical
            # intervals reach 1.0, a point inside a wide band sits at the floor.
            narrow, wide = min(span_a, span_b), max(span_a, span_b)
            tightness = (narrow + 1e-9) / (wide + 1e-9)
            return float(subset_floor + (1.0 - subset_floor) * tightness)

        if union <= 0:                       # two identical point values
            return 1.0
        return float(max(0.0, min(1.0, inter / union)))

    gap = -inter
    if gap <= neutral_gap:
        return 0.0

    excess = gap - neutral_gap
    return float(-min(1.0, excess / max(decay, 1e-6)))


def compare_categorical(a: str | None, b: str | None, *, mismatch: float = 0.0) -> float | None:
    """Categorical agreement on the same signed scale. None means no evidence.

    ``mismatch`` is what disagreement is worth, and it belongs to the caller
    because it varies enormously by attribute. Blood type does not change, so a
    recorded disagreement is real evidence against. Build is a subjective word
    chosen by two different observers years apart, so a disagreement is close to
    worthless and should sit near zero rather than punish a candidate.
    """
    if a is None or b is None:
        return None
    if not str(a).strip() or not str(b).strip():
        return None
    return 1.0 if str(a).strip().lower() == str(b).strip().lower() else mismatch
