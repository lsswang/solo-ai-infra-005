"""Batch planner: choose a bounded forward-batch size from measured cost.

A "reasonable batch bound" is chosen from a measured forward-cost curve
(``bench/measure`` -> ``bench/batch_profile.json``) rather than assumed:

* among the measured batch sizes >= ``MIN_CANDIDATE`` (small batches below that
  are dominated by per-call overhead and are not representative), take the
  largest whose amortised per-item cost is within ``SLACK`` of the best
  amortised cost in that range -- i.e. the knee of the cost curve;
* additionally cap the padded-frame volume of one forward pass by
  ``FRAME_BUDGET`` frames, using the longest sample in the batch.

The knee plus the frame budget is the reasonable bound.  Crucially the batch
size affects only throughput: padded/undeclared frames never enter the
reduction, so scores are bit-identical at every batch size (proved by
``bench/equivalence`` and ``tests/test_scoring.py``).
"""

from __future__ import annotations

import json
import os

FRAME_BUDGET = 6144          # padded frames per forward pass
MIN_CANDIDATE = 4            # ignore sub-overhead-dominated tiny batches
SLACK = 1.25                 # accept within 25% of the best amortised cost

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROFILE = os.path.join(_HERE, os.pardir, "bench", "batch_profile.json")

_DEFAULT_PROFILE = {
    "points": [
        {"batch": 8, "per_item_ms": 0.0532},
        {"batch": 16, "per_item_ms": 0.0541},
        {"batch": 32, "per_item_ms": 0.0683},
        {"batch": 48, "per_item_ms": 0.0626},
        {"batch": 96, "per_item_ms": 0.0856},
    ]
}


def _load_profile() -> dict | None:
    try:
        with open(_PROFILE) as fh:
            obj = json.load(fh)
        if not obj.get("points"):
            return None
        return obj
    except (FileNotFoundError, ValueError):
        return None


def choose_batch_size(longest_len: int = 96, profile: dict | None = None) -> int:
    """Pick an item-batch size honoring the cost knee and the frame budget."""
    frame_cap = max(1, int(FRAME_BUDGET // max(1, longest_len)))
    profile = profile if profile is not None else (_load_profile() or _DEFAULT_PROFILE)
    points = [(int(p["batch"]), float(p["per_item_ms"])) for p in profile["points"]]
    cand = [(b, c) for b, c in points if b >= MIN_CANDIDATE]
    if not cand:
        cand = points
    best = min(c for _, c in cand)
    qualifying = [b for b, c in cand if c <= best * SLACK]
    knee = max(qualifying) if qualifying else min(b for b, _ in cand)
    return max(1, min(knee, frame_cap))


def plan(batch: list, len_of, longest_len: int = 96, profile: dict | None = None) -> list[list[int]]:
    """Return forward-batch index groups for a flat item list."""
    if not batch:
        return []
    size = choose_batch_size(longest_len, profile)
    return [list(range(i, min(i + size, len(batch)))) for i in range(0, len(batch), size)]
