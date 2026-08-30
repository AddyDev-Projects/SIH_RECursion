"""Choose the face-match threshold from data instead of inheriting a guess.

    # on your own labelled photographs — the only result worth trusting
    python scripts/calibrate_face.py --images ./faces --fmr 1e-4

    # plumbing check on synthetic fixtures, when you have no corpus yet
    python scripts/calibrate_face.py --synthetic --subjects 40

``--images`` expects one directory per person:

    faces/
      person-001/  a.jpg  b.jpg  c.jpg
      person-002/  a.jpg  b.jpg
      ...

Every pair within a directory is genuine; every pair across directories is an
impostor. The threshold is then taken as the quantile of the **impostor**
distribution at your target false-match rate, which is the procedure InsightFace
documents: pick the largest score impostors are allowed to reach, and accept
nothing below it.

Why this matters more here than in most systems: a false match in a
missing-person index sends officers to the wrong family. The two errors are not
symmetric, so the threshold should not be chosen by maximising accuracy.

The synthetic mode measures the *fallback descriptor's* plumbing. It cannot
calibrate ArcFace — the fixtures are drawn shapes and a real detector correctly
finds no face in them. Use real photographs.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings                              # noqa: E402
from app.services.vision import ARCFACE_MODEL, get_client    # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Probability a random genuine pair outscores a random impostor pair."""
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos, n_neg = len(genuine), len(impostor)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """(EER, threshold at the EER)."""
    candidates = np.unique(np.concatenate([genuine, impostor]))
    best_gap, t = float("inf"), 0.0
    for candidate in candidates:
        far = float((impostor >= candidate).mean()) if impostor.size else 0.0
        frr = float((genuine < candidate).mean()) if genuine.size else 0.0
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap, t = gap, float(candidate)

    far = float((impostor >= t).mean()) if impostor.size else 0.0
    frr = float((genuine < t).mean()) if genuine.size else 0.0
    return (far + frr) / 2.0, float(t)


def embed_directory(root: Path) -> dict[str, list[np.ndarray]]:
    """One list of embeddings per person directory, skipping unusable images."""
    client = get_client()
    client.warm()

    people: dict[str, list[np.ndarray]] = {}
    skipped: list[tuple[str, list[str]]] = []

    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        vectors = []
        for image in sorted(person_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            quality = client.check_quality(image)
            if not quality.usable:
                skipped.append((str(image), quality.flags))
                continue
            result = client.get_embedding(image, quality=quality)
            if result.ok:
                vectors.append(np.asarray(result.vector, dtype=np.float32))
        if vectors:
            people[person_dir.name] = vectors

    if skipped:
        print(f"skipped {len(skipped)} unusable image(s):")
        for path, flags in skipped[:8]:
            print(f"    {path}  ({', '.join(flags)})")
        if len(skipped) > 8:
            print(f"    … and {len(skipped) - 8} more")
        print()

    return people


def pairs_from(people: dict[str, list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    client = get_client()
    genuine, impostor = [], []

    for vectors in people.values():
        for a, b in itertools.combinations(vectors, 2):
            genuine.append(client.cosine_similarity(a, b))

    names = list(people)
    for i, j in itertools.combinations(range(len(names)), 2):
        for a in people[names[i]]:
            for b in people[names[j]]:
                impostor.append(client.cosine_similarity(a, b))

    return np.asarray(genuine, dtype=np.float64), np.asarray(impostor, dtype=np.float64)


def synthetic_pairs(subjects: int) -> tuple[np.ndarray, np.ndarray]:
    from app.synthetic import write_portrait

    client = get_client()
    client.warm()
    degradations = [{}, {"blur": 1, "brightness": 0.85, "noise": 0.010},
                    {"blur": 2, "brightness": 1.12, "noise": 0.004}]

    people: dict[str, list[np.ndarray]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(subjects):
            vectors = []
            for v, kw in enumerate(degradations):
                path = Path(tmp) / f"s{s}_{v}.png"
                write_portrait(path, s, v, **kw)
                result = client.get_embedding(path)
                if result.ok:
                    vectors.append(np.asarray(result.vector, dtype=np.float32))
            if vectors:
                people[f"s{s}"] = vectors
    return pairs_from(people)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="directory of per-person subdirectories")
    parser.add_argument("--synthetic", action="store_true", help="plumbing check on fixtures")
    parser.add_argument("--subjects", type=int, default=30)
    parser.add_argument("--fmr", type=float, default=None,
                        help=f"target false-match rate (default {settings.face_target_fmr})")
    args = parser.parse_args()

    if not args.images and not args.synthetic:
        parser.error("pass --images DIR (recommended) or --synthetic")

    target_fmr = args.fmr if args.fmr is not None else settings.face_target_fmr
    client = get_client()
    client.warm()
    backend = client.provider.name

    print(f"backend : {backend}")
    print(f"device  : {settings.face_device}")
    print(f"current : threshold {client.calibration()['threshold']} "
          f"(CASEINTEL_FACE_MATCH_THRESHOLD)\n")

    if args.synthetic:
        if backend == ARCFACE_MODEL:
            print("WARNING: synthetic fixtures are drawn shapes, and a real detector")
            print("         finds no face in them. This mode cannot calibrate ArcFace.")
            print("         Run with --images against real photographs.\n")
        genuine, impostor = synthetic_pairs(args.subjects)
    else:
        if not args.images.is_dir():
            print(f"No such directory: {args.images}", file=sys.stderr)
            return 2
        people = embed_directory(args.images)
        if len(people) < 2:
            print("Need at least two people with usable images.", file=sys.stderr)
            return 2
        print(f"people  : {len(people)}   images embedded: "
              f"{sum(len(v) for v in people.values())}")
        genuine, impostor = pairs_from(people)

    if genuine.size == 0 or impostor.size == 0:
        print("\nNot enough pairs to calibrate.", file=sys.stderr)
        print("With ArcFace loaded this usually means no face was detected in the "
              "images — check the quality flags above.", file=sys.stderr)
        return 1

    print(f"pairs   : {genuine.size} genuine, {impostor.size} impostor\n")
    print(f"genuine  cosine: mean {genuine.mean():+.4f}  min {genuine.min():+.4f}  "
          f"max {genuine.max():+.4f}")
    print(f"impostor cosine: mean {impostor.mean():+.4f}  min {impostor.min():+.4f}  "
          f"max {impostor.max():+.4f}")

    auc = roc_auc(genuine, impostor)
    eer, eer_threshold = equal_error_rate(genuine, impostor)
    print(f"\nROC AUC : {auc:.4f}")
    print(f"EER     : {eer:.4f} at cosine {eer_threshold:+.4f}")

    # The operating point: the largest score impostors are allowed to reach.
    chosen = float(np.quantile(impostor, 1.0 - target_fmr))
    caught = float((genuine >= chosen).mean())
    print(f"\nAt a target false-match rate of {target_fmr:g}:")
    print(f"  threshold            {chosen:+.4f}")
    print(f"  genuine pairs caught {caught:.1%}   (true accept rate)")
    if impostor.size < 1.0 / target_fmr:
        print(f"  NOTE: {impostor.size} impostor pairs cannot resolve a rate of "
              f"{target_fmr:g}.")
        print(f"        You need at least {int(1.0 / target_fmr):,} for that "
              f"quantile to mean anything.")

    reliability = max(0.0, 1.0 - 2.0 * eer)
    print("\nPut this in backend/.env:")
    print(f"  CASEINTEL_FACE_MATCH_THRESHOLD={chosen:.4f}")
    print("\nAnd update CALIBRATION in app/services/vision.py:")
    print(f'  "{backend}": {{"threshold": {chosen:.4f}, '
          f'"reliability": {reliability:.2f}, "eer": {eer:.4f}}},')
    print("\nReliability scales how much of the evidence budget facial similarity")
    print("receives. It is derived from the measured EER, so a weak backend cannot")
    print("speak with the authority of a strong one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
