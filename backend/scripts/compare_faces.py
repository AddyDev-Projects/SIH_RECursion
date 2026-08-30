"""Compare two face images locally. No network, no API key, no upload.

    python scripts/compare_faces.py a.jpg b.jpg
    python scripts/compare_faces.py a.jpg b.jpg --json

Prints each image's quality assessment and the identity similarity between
them, kept separate on purpose: "can this image support a comparison" and "do
these two look like the same person" are different questions, and merging them
is how a blurred non-match becomes a confident lead.

Exit code is 0 when both images are usable and the pair clears the configured
threshold, 1 otherwise — so it can be used in a shell check.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings                              # noqa: E402
from app.services.vision import ARCFACE_MODEL, get_client    # noqa: E402


def show_quality(label: str, path: str, report) -> None:
    mark = " ok " if report.usable else "WARN"
    print(f"[{mark}] {label}: {path}")
    print(f"        quality {report.quality_score:.3f}   faces {report.face_count}"
          f"   {report.detail.get('resolution_label', '?')} resolution")
    parts = "  ".join(f"{k}={v:.2f}" for k, v in report.components.items())
    print(f"        {parts}")
    if report.detail.get("yaw") is not None:
        print(f"        pose: yaw {report.detail['yaw']:.1f}°  "
              f"pitch {report.detail['pitch']:.1f}°  roll {report.detail['roll']:.1f}°")
    if report.flags:
        print(f"        flags: {', '.join(report.flags)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_a")
    parser.add_argument("image_b")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    for p in (args.image_a, args.image_b):
        if not Path(p).exists():
            print(f"No such file: {p}", file=sys.stderr)
            return 2

    started = time.perf_counter()
    client = get_client()
    client.warm()
    load_ms = (time.perf_counter() - started) * 1000

    if args.json:
        print(json.dumps(client.compare_faces(args.image_a, args.image_b), indent=2))
        return 0

    health = client.health()
    print(f"backend  : {health['backend']}")
    print(f"device   : {health['device']}   (loaded in {load_ms:.0f}ms)")
    print(f"threshold: {health['calibration']['threshold']}  "
          f"(CASEINTEL_FACE_MATCH_THRESHOLD)")
    if not health["real_arcface"]:
        print("\nNOTE: running on the local descriptor, not face recognition.")
        print("      Install real weights:  pip install -r requirements-models.txt")
    print()

    qa = client.check_quality(args.image_a)
    qb = client.check_quality(args.image_b)
    show_quality("reference", args.image_a, qa)
    show_quality("candidate", args.image_b, qb)

    started = time.perf_counter()
    result = client.compare_faces(args.image_a, args.image_b)
    elapsed = (time.perf_counter() - started) * 1000

    print(f"\ncosine similarity : {result['similarity']:+.4f}")
    print(f"evidence score    : {result['score']:.4f}   (0.5 = at the threshold)")
    print(f"limiting quality  : {result['limiting_quality']:.3f}"
          f"   — the weaker image governs")
    print(f"usable comparison : {result['usable']}")
    print(f"computed in       : {elapsed:.0f}ms, entirely on this machine")

    if not result["usable"]:
        print("\nThis pair cannot support an identity comparison. The similarity above")
        print("is reported for completeness; do not read it as evidence.")
        return 1

    threshold = result["threshold"]
    if result["similarity"] >= threshold:
        print(f"\nAbove the {threshold} threshold — consistent with the same person.")
        print("That is a lead for an officer to verify, not an identification.")
        return 0

    print(f"\nBelow the {threshold} threshold — no facial support for a match.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
