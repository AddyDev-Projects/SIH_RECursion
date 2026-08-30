"""Name comparison, deliberately asymmetric.

A name is the most tempting field in the record and the most dangerous one to
score symmetrically. Records spell the same person a dozen ways — transliteration
("Sanjay"/"Sanjai"), initials, patronymics, married names, aliases, plain
typing errors — and an unidentified-person record usually has no name at all.

So this module follows one rule, from the project's own specification:

    Match      -> a small positive score.
    Mismatch   -> no effect.
    Missing    -> no effect.

The asymmetry is the safety property. A name that agrees is genuine corroborating
evidence and is credited. A name that disagrees is *not* evidence of a different
person, because the far likelier explanation is that one of the two records is
written differently — so it returns ``None``, the same as an unrecorded field,
and cannot remove a candidate from consideration.

Nothing here can lower a score. That is the entire design.
"""
from __future__ import annotations

import re
import unicodedata

# Fragments that carry no identifying signal and would otherwise create false
# agreement between unrelated people.
_HONORIFICS = {
    "mr", "mrs", "ms", "miss", "master", "shri", "sri", "smt", "shrimati",
    "kum", "kumari", "dr", "prof", "late", "s", "d", "w", "o", "so", "do", "wo",
}

_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalise(name: str | None) -> list[str]:
    """Lower-case, strip accents and honorifics, split into tokens."""
    if not name:
        return []
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _PUNCTUATION.sub(" ", text.lower())
    tokens = [t for t in _WHITESPACE.split(text) if t]
    return [t for t in tokens if t not in _HONORIFICS and len(t) > 1]


def _initials(tokens: list[str]) -> set[str]:
    return {t[0] for t in tokens if t}


def similarity(a: str | None, b: str | None) -> float | None:
    """Agreement in [0, 1], or ``None`` when the pair teaches us nothing.

    ``None`` covers both "not recorded" and "recorded but different", which are
    treated identically on purpose — see the module docstring.
    """
    left, right = normalise(a), normalise(b)
    if not left or not right:
        return None

    shared = set(left) & set(right)
    if shared:
        # Jaccard over tokens: "Ravi Kumar" vs "Ravi Kumar Singh" agrees
        # substantially without being asserted as identical.
        union = set(left) | set(right)
        return len(shared) / len(union)

    # No whole token in common. One narrow exception: an abbreviated record
    # ("R. Kumar" against "Ravi Kumar") shares a surname and an initial. The
    # surname must match for this to fire, so unrelated names cannot reach it.
    if left[-1] == right[-1] and _initials(left[:-1]) & _initials(right[:-1]):
        return 0.5

    return None
