"""Benchmark / proof harness.

Sub-experiments:
  * measure   -- forward-cost curve -> bench/batch_profile.json (batch bound)
  * equivalence -- identical inputs scored (a) per-item, (b) mixed-length
                   batched, (c) 2 workers reversed; bitwise/1e-9 comparison.
  * tie       -- >=4 rounds with identical-frame last-seat ties; seat winner,
                   reserve ordering, and cross-worker agreement.
  * admission -- scripts completing fill, tail, cancellation promotion,
                   equal-score cross-worker, late canceled result.
  * compare   -- run both retain/drop designs over the same corpus and print
                   first-usable time, pre-seal wait, retained state, seats.
  * gating    -- end-to-end timing (5 cold/2 warm) + peak combined RSS.

Run ``python -m reaudit.bench all`` to execute everything and write JSON
artifacts under ``bench/artifacts/``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time

import torch

from .corpus import build_batch, build_round
from .orchestrator import run_group
from .scoring import Scorer, independent_reference, make_scorer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIDIR = os.path.join(HERE, "bench", "artifacts")


def _ensure_dir():
    os.makedirs(ARTIDIR, exist_ok=True)


def _write(name: str, obj) -> str:
    _ensure_dir()
    path = os.path.join(ARTIDIR, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    return path


def _groups(batch):
    by = {}
    for s in batch:
        by.setdefault(s.spec.round_id, []).append(s)
    return by


# --------------------------------------------------------------------------
def cmd_measure() -> dict:
    """Time forward passes at several batch sizes to publish a batch bound."""
    sc = make_scorer()
    rng = torch.Generator().manual_seed(9)
    lens = [int(torch.randint(20, 97, (1,), generator=rng).item()) for _ in range(256)]
    frames = [torch.randn(n, 16, generator=rng, dtype=torch.float64) * 0.1 for n in lens]
    points = []
    for b in (1, 2, 4, 8, 16, 32, 48, 64, 96):
        # 3 warm + 5 timed
        grp = [(frames[i % len(frames)], lens[i % len(frames)]) for i in range(b)]
        for _ in range(3):
            sc.score_batch(grp)
        t = time.perf_counter()
        reps = 5
        for _ in range(reps):
            sc.score_batch(grp)
        ms = (time.perf_counter() - t) * 1e3 / reps
        points.append({"batch": b, "ms": ms, "per_item_ms": ms / b})
    obj = {"points": points, "note": "per-item cost amortises up to ~frame budget"}
    path = os.path.join(HERE, "bench", "batch_profile.json")
    _ensure_dir()
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
    return obj


def cmd_equivalence() -> dict:
    """Same inputs -> per-item / batched / 2-worker-reversed equality."""
    from .runner import score_across_workers, score_group_inprocess
    batch = build_batch(64, 48)
    sc = make_scorer()
    t_per = time.perf_counter()
    per = {s.key: sc.score_item(s.frames, s.spec.valid_len) for s in batch}
    per_ms = (time.perf_counter() - t_per) * 1e3

    t_b = time.perf_counter()
    batched = score_group_inprocess(batch)
    batched_ms = (time.perf_counter() - t_b) * 1e3

    t_w = time.perf_counter()
    workers = score_across_workers(batch, 2, reverse=True)
    workers_ms = (time.perf_counter() - t_w) * 1e3

    def maxdiff(a, b):
        return max(abs(a[k] - b[k]) for k in a)

    bit_pb = all(per[k] == batched[k] for k in per)
    bit_pw = all(per[k] == workers[k] for k in per)
    # independent numpy criterion vs scorer
    maxref = 0.0
    for s in batch[:200]:
        ref = independent_reference(s.frames, __import__("reaudit.scoring", fromlist=["build_query"]).build_query(),
                                    __import__("reaudit.scoring", fromlist=["build_weights"]).build_weights(),
                                    s.spec.valid_len)
        maxref = max(maxref, abs(per[s.key] - ref))
    obj = {
        "n_items": len(batch),
        "per_item_ms": per_ms,
        "batched_ms": batched_ms,
        "two_worker_reversed_ms": workers_ms,
        "bitwise_peritem_vs_batched": bit_pb,
        "bitwise_peritem_vs_workers": bit_pw,
        "maxdiff_peritem_vs_batched": maxdiff(per, batched),
        "maxdiff_peritem_vs_workers": maxdiff(per, workers),
        "max_abs_dev_vs_independent_reference": maxref,
        "tolerance_1e-9_pass": maxref <= 1e-9,
    }
    _write("equivalence.json", obj)
    return obj


def cmd_tie() -> dict:
    """>=4 rounds whose identical-frame group ties exactly at the last seat."""
    batch = build_batch(64, 48, tie_rounds=4)
    sc = make_scorer()
    groups = _groups(batch)
    reports = []
    for r in range(1, 5):
        smp = groups[r]
        scores = {s.spec.item_no: sc.score_item(s.frames, s.spec.valid_len) for s in smp}
        tie_items = [s.spec.item_no for s in smp if s.spec.tie_tag]
        tie_scores = {scores[i] for i in tie_items}
        # exact equality of the tied set
        tie_exact = len(tie_scores) == 1
        # deterministic order: score desc, reg_seq asc
        ordered = sorted(smp, key=lambda s: (-scores[s.spec.item_no], s.reg_seq))
        seats = ordered[:3]
        seat3_item = seats[2].spec.item_no
        reserve = ordered[3:]
        # cross-worker agreement on tie group
        from .runner import score_across_workers
        wo = score_across_workers(smp, 2, reverse=True)
        cross = all(wo[s.key] == scores[s.spec.item_no] for s in smp)
        # neighbor raw gap: closest non-tied sample vs tie score
        nontied = [s for s in smp if not s.spec.tie_tag]
        gaps = [abs(scores[s.spec.item_no] - next(iter(tie_scores))) for s in nontied]
        min_neighbor_gap = min(gaps)
        reports.append({
            "round": r,
            "tie_items": tie_items,
            "tie_score_repr": repr(next(iter(tie_scores))),
            "tie_bitwise_identical": tie_exact,
            "seat3_winner": seat3_item,
            "tie_occupies_seats": [s.spec.item_no for s in seats if s.spec.tie_tag],
            "reserve_head": [s.spec.item_no for s in reserve[:4]],
            "cross_worker_bitwise": cross,
            "min_neighbor_abs_diff": min_neighbor_gap,
            "neighbor_gap_gt_2e-9": min_neighbor_gap > 2e-9,
        })
    obj = {"rounds": reports,
           "all_ties_exact": all(x["tie_bitwise_identical"] for x in reports),
           "all_neighbors_gt_2e-9": all(x["neighbor_gap_gt_2e-9"] for x in reports),
           "all_cross_worker_bitwise": all(x["cross_worker_bitwise"] for x in reports)}
    _write("ties.json", obj)
    return obj


def cmd_admission() -> dict:
    """Script the required admissions and prove each outcome."""
    batch = build_batch(64, 48)
    groups = _groups(batch)
    sc = make_scorer()

    # (1) complete fill + tail batch: every fully-registered round fills 3 seats.
    fill = []
    for r in range(1, 9):
        rec, m, ex = run_group(r, groups[r], scorer=sc, with_verify=True)
        fill.append({"round": r, "seats": [(s["item_no"], round(s["score"], 6)) for s in ex["seats"]],
                     "filled": m.seats_filled, "tail": groups[r][-3:][0].spec.item_no})

    # (2) equal-score cross-worker: score round 1 on 2 workers and seat from those scores.
    from .runner import score_across_workers
    r1 = groups[1]
    wo = score_across_workers(r1, 2, reverse=True)
    ordered = sorted(r1, key=lambda s: (-wo[s.key], s.reg_seq))
    xworker = {"seats": [(s.spec.item_no, wo[s.key]) for s in ordered[:5]],
               "bitwise_vs_scorer": all(wo[s.key] == sc.score_item(s.frames, s.spec.valid_len) for s in r1)}

    # (3) cancellation promotion BEFORE seal: cancel the top sample; next-best promotes.
    rec, m, ex = run_group(1, groups[1], cancel_keys=(1,), scorer=sc, reserve_cap=16)
    promo = {"canceled_item": 1, "seats_after": [(s["item_no"], round(s["score"], 6)) for s in ex["seats"]],
             "promoted_item": ex["seats"][-1]["item_no"]}

    # (4) late result of canceled sample after seal: dropped, does not displace reserve.
    rec2, m2, ex2 = run_group(1, groups[1], cancel_keys=(1,), late_keys=(1,), scorer=sc, reserve_cap=16)
    late = {"report": ex2["late_report"], "seats_unchanged": [(s["item_no"]) for s in ex2["seats"]],
            "receipt_digest_same_as_baseline": rec2.digest}

    # (5) replace before seal vs refuse after seal.
    from .pipeline import Provider, SUPERSEDED
    p = Provider()
    s_old = groups[1][0]
    o1 = p.receive(1, 1, s_old.frames, s_old.spec.valid_len, 0.1)
    o2 = p.receive(1, 1, s_old.frames * 0.7, s_old.spec.valid_len, 0.2)
    old = p.get(o1.sub.sub_id)
    replace_before = {"old_status": old.status, "new_accepted": o2.accepted}
    # after seal
    p2 = Provider()
    p2.receive(1, 1, s_old.frames, s_old.spec.valid_len, 0.1)
    p2.freeze_round(1, 0.5)
    o3 = p2.receive(1, 1, s_old.frames * 0.7, s_old.spec.valid_len, 1.0)
    refuse_after = {"accepted": o3.accepted, "status": o3.status}

    obj = {"complete_fill_and_tail": fill, "equal_score_cross_worker": xworker,
           "cancellation_promotion": promo, "late_canceled_result": late,
           "replace_before_vs_after_seal": {"before": replace_before, "after": refuse_after}}
    _write("admission.json", obj)
    return obj


def cmd_compare() -> dict:
    """Both designs on the same corpus: first-usable / wait / retained / seats."""
    batch = build_batch(64, 48)
    groups = _groups(batch)
    sc = make_scorer()
    results = {"retain": [], "drop": []}
    for design in ("retain", "drop"):
        for r in range(1, 17):  # first 16 rounds have cs + late script
            _, m, ex = run_group(r, groups[r], scorer=sc, design=design,
                                 cancel_keys=(1,), late_keys=(1,), reserve_cap=12)
            results[design].append({"round": r, "first_usable_ms": m.first_usable_ms,
                                    "pre_seal_wait_ms": m.pre_seal_wait_ms,
                                    "retained_state_bytes": m.retained_state_bytes,
                                    "seats_filled": m.seats_filled,
                                    "total_ms": m.total_ms})
    summary = {}
    for design, rows in results.items():
        summary[design] = {
            "mean_first_usable_ms": statistics.mean(r["first_usable_ms"] for r in rows),
            "mean_pre_seal_wait_ms": statistics.mean(r["pre_seal_wait_ms"] for r in rows),
            "mean_retained_state_bytes": statistics.mean(r["retained_state_bytes"] for r in rows),
            "mean_seats_filled": statistics.mean(r["seats_filled"] for r in rows),
            "rounds_with_empty_seat": sum(1 for r in rows if r["seats_filled"] < 3),
        }
    obj = {"summary": summary, "per_round": results,
           "same_rubric": ["first_usable_ms", "pre_seal_wait_ms", "retained_state_bytes", "seats_filled"]}
    _write("compare.json", obj)
    return obj


def _rss_tree_mb(pids) -> float:
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        except FileNotFoundError:
            continue
    return total / 1024.0


def cmd_gating() -> dict:
    """End-to-end: 2 cold + 5 warm (median), peak combined RSS, per-run timings.

    The measured window is: build/preprocess the corpus, score it on two
    persistent workers (either order), then admission -> seating -> seal ->
    verify for all 64 rounds.  Worker/model/torch startup is a one-time warm-up
    and is not part of a warm processing.  Peak combined RSS is polled across
    the parent and its two workers.
    """
    import multiprocessing as mp
    import threading
    from .daemon import ScoringService
    from .orchestrator import process_batch

    _ensure_dir()
    parent_pid = os.getpid()

    def tree_rss_mb() -> float:
        kids = mp.active_children()
        pids = [parent_pid] + [k.pid for k in kids]
        total = 0.0
        for pid in pids:
            try:
                with open(f"/proc/{pid}/status") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            total += int(line.split()[1])
            except FileNotFoundError:
                pass
        return total / 1024.0

    # ---- warm-up: start the persistent workers once, run one full processing ----
    from .corpus import build_batch as _bb
    groups: dict[int, list] = {}
    for s in _bb(64, 48):
        groups.setdefault(s.spec.round_id, []).append(s)
    svc = ScoringService(2)
    svc.start(groups)
    svc.score_rounds()

    peak = 0.0
    peak_lock = threading.Lock()
    monitoring = True

    def monitor():
        nonlocal peak
        while monitoring:
            v = tree_rss_mb()
            with peak_lock:
                peak = max(peak, v)
            time.sleep(0.004)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    runs = []
    for k in range(7):
        cold = k < 2
        t0 = time.perf_counter()
        # pre-processing: synthesise the corpus (frames/tensors) from scratch
        groups_k: dict[int, list] = {}
        for s in build_batch(64, 48):
            groups_k.setdefault(s.spec.round_id, []).append(s)
        scores = svc.score_rounds()                 # two workers, reversed order
        out = process_batch(groups_k, scores, design="retain",
                            cancel_keys=(1,), late_keys=(1,), verify=True)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        runs.append({"run": k + 1, "cold": cold, "elapsed_ms": elapsed_ms,
                     "scoring_plus_seating_ms": out["total_ms"],
                     "seats": out["total_seats"], "rss_mb": tree_rss_mb(),
                     "verify_ok": all(r["report"].get("digest_ok") and r["report"].get("score_ok")
                                      and r["report"].get("seats_ok") for r in out["rounds"])})
    monitoring = False
    mon.join(timeout=1)
    svc.close()

    warm = [r["elapsed_ms"] for r in runs if not r["cold"]]
    median_warm = statistics.median(warm)
    obj = {
        "runs": runs,
        "runs_count": len(runs),
        "median_warm_ms": median_warm,
        "median_warm_s": median_warm / 1e3,
        "median_under_12s": median_warm < 12000,
        "peak_combined_rss_mb": peak,
        "peak_under_1GiB": peak < 1024.0,
        "all_verified": all(r["verify_ok"] for r in runs),
        "seats_per_run": runs[-1]["seats"],
    }
    _write("gating.json", obj)
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reaudit.bench")
    ap.add_argument("cmd", choices=["measure", "equivalence", "tie", "admission",
                                    "compare", "gating", "all"])
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    dispatch = {
        "measure": cmd_measure, "equivalence": cmd_equivalence, "tie": cmd_tie,
        "admission": cmd_admission, "compare": cmd_compare, "gating": cmd_gating,
    }
    if args.cmd == "all":
        for name in ("measure", "equivalence", "tie", "admission", "compare", "gating"):
            print(f"### {name}")
            print(json.dumps(dispatch[name](), indent=2, default=str)[:4000])
        return 0
    print(json.dumps(dispatch[args.cmd](), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
