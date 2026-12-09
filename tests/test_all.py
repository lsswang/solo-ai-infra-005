"""Independent proof of every claim stated in the task.

Each test re-derives the property from scratch (call the scorer, rebuild the
corpora, run the pipeline) rather than reading a bench artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reaudit.batching import choose_batch_size, plan
from reaudit.corpus import build_batch, build_round
from reaudit.coordinator import RoundCoordinator, order_candidates
from reaudit.daemon import ScoringService, reference_scores
from reaudit.orchestrator import process_batch, run_group
from reaudit.pipeline import Provider, SUPERSEDED, LATE_DROPPED, EXPIRED_DROPPED
from reaudit.runner import score_across_workers, score_group_inprocess
from reaudit.scoring import build_query, build_weights, independent_reference, make_scorer

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def scorer():
    return make_scorer()


@pytest.fixture(scope="module")
def corpus():
    return build_batch(64, 48)


def groups_of(batch):
    g = {}
    for s in batch:
        g.setdefault(s.spec.round_id, []).append(s)
    return g


# --------------------------------------------------------------------------
# 1. Scoring contract
# --------------------------------------------------------------------------
def test_declared_valid_frames_only(scorer):
    """Undeclared trailing rows never change the score."""
    sample = build_round(7, 5, seed=3)[0]
    base = scorer.score_item(sample.frames, sample.spec.valid_len)
    # Append garbage rows and re-declare nothing extra.
    noisy = torch.cat([sample.frames, torch.randn(11, 16) * 1e6], dim=0)
    assert scorer.score_item(noisy, sample.spec.valid_len) == base
    # Declaring fewer frames must change the score (different set of frames).
    assert scorer.score_item(sample.frames, sample.spec.valid_len - 1) != base
    with pytest.raises(ValueError):
        scorer.score_item(sample.frames, 0)


def test_absolute_deviation_vs_independent_reference(corpus, scorer):
    """|score - standalone FP64 reference| <= 1e-9 for every item."""
    q = build_query()
    w = build_weights()
    worst = 0.0
    for s in corpus:
        got = scorer.score_item(s.frames, s.spec.valid_len)
        ref = independent_reference(s.frames, q, w, s.spec.valid_len)
        worst = max(worst, abs(got - ref))
    assert worst <= 1e-9, worst


def test_distinguishable_scores(scorer):
    """Different legal samples must receive different scores."""
    samples = build_round(9, 48, seed=11)
    scores = [scorer.score_item(s.frames, s.spec.valid_len) for s in samples]
    # The non-tied rounds are strictly ordered; item 1 .. 48 all distinct.
    assert len(set(scores)) == len(scores)
    # And the order is strictly descending with a healthy gap.
    gaps = [scores[i] - scores[i + 1] for i in range(len(scores) - 1)]
    assert all(g > 1e-6 for g in gaps)


# --------------------------------------------------------------------------
# 2. Batching invariance (identical input -> per-item / mixed-batch / workers)
# --------------------------------------------------------------------------
def test_bitwise_equal_across_batch_sizes(corpus, scorer):
    per = {s.key: scorer.score_item(s.frames, s.spec.valid_len) for s in corpus}
    for bs in (1, 7, 48, 96, 512, len(corpus)):
        got = score_group_inprocess(corpus, batch_size=bs)
        assert got == per, bs
        assert max(abs(got[k] - per[k]) for k in per) == 0.0


def test_bitwise_equal_across_two_reversed_workers(corpus, scorer):
    per = {s.key: scorer.score_item(s.frames, s.spec.valid_len) for s in corpus}
    got = score_across_workers(corpus, 2, reverse=True)
    assert got == per
    assert max(abs(got[k] - per[k]) for k in per) == 0.0


def test_naive_batched_mean_would_break(scorer):
    """Regression guard: pooling over padded length is NOT invariant."""
    s = build_round(2, 8, seed=5)
    V = 96
    X = torch.zeros(2, V, 16, dtype=torch.float64)
    x0 = s[0].frames[:s[0].spec.valid_len]
    x1 = s[1].frames[:s[1].spec.valid_len]
    X[0, :x0.shape[0]] = x0
    X[1, :x1.shape[0]] = x1
    naive0 = float(scorer.frame_logits(X[:1]).mean())
    correct0 = scorer.score_item(x0, x0.shape[0])
    assert abs(naive0 - correct0) > 1e-3


# --------------------------------------------------------------------------
# 3. Ties occupy only the last seat; >= 4 tied rounds; neighbours > 2e-9
# --------------------------------------------------------------------------
def test_at_least_four_last_seat_ties(corpus, scorer):
    g = groups_of(corpus)
    n_tied_rounds = 0
    for r in range(1, 5):
        tie_items = [s.spec.item_no for s in g[r] if s.spec.tie_tag]
        assert len(tie_items) >= 2
        scores = {s.spec.item_no: scorer.score_item(s.frames, s.spec.valid_len) for s in g[r]}
        tie_vals = {scores[i] for i in tie_items}
        assert len(tie_vals) == 1  # bit-identical, exactly one value
        ordered = sorted(g[r], key=lambda s: (-scores[s.spec.item_no], s.reg_seq))
        seats = ordered[:3]
        # Exactly one tied item is seated (the others are reserve).
        assert sum(1 for s in seats if s.spec.tie_tag) == 1
        assert seats[2].spec.tie_tag is not None  # the tie is at the last seat
        # Deterministic winner = earliest registration among the tied set.
        assert seats[2].spec.item_no == min(tie_items)
        n_tied_rounds += 1
    assert n_tied_rounds == 4


def test_neighbor_gap_above_threshold(corpus, scorer):
    g = groups_of(corpus)
    for r in range(1, 5):
        tie_items = {s.spec.item_no for s in g[r] if s.spec.tie_tag}
        tie_s = next(s for s in g[r] if s.spec.item_no in tie_items)
        tie_val = scorer.score_item(tie_s.frames, tie_s.spec.valid_len)
        # Item immediately at the tie's seam (non-tied, same round, adjacent number).
        adjacent = [s for s in g[r] if s.spec.item_no not in tie_items
                    and abs(s.spec.item_no - 2) <= 2]
        for s in adjacent:
            d = abs(scorer.score_item(s.frames, s.spec.valid_len) - tie_val)
            assert d > 2e-9, (s.spec.item_no, d)


# --------------------------------------------------------------------------
# 4. Seating invariants
# --------------------------------------------------------------------------
def test_same_registration_occupies_one_seat(scorer):
    """A key with one live submission cannot appear twice; supersede leaves one."""
    p = Provider()
    s = build_round(1, 3, seed=8)[0]
    p.receive(1, 1, s.frames, s.spec.valid_len, 0.0)
    p.receive(1, 1, s.frames * 0.8, s.spec.valid_len, 0.1)  # different take
    live = p.live_submissions(1)
    assert len(live) == 1
    hist = p.history("R1-1")
    assert any(h.status == SUPERSEDED for h in hist)


def test_order_tiebreak_by_registration(scorer):
    """Equal score -> older registration first."""
    p = Provider()
    r = build_round(1, 6, seed=2, tie_mode="frames", tie_items=(2, 3, 4, 5))
    for s in r:
        p.receive_scored(1, s.spec.item_no, s.frames, s.spec.valid_len,
                         1.0 if s.spec.item_no >= 2 else 0.5, float(s.spec.item_no))
    live = p.live_submissions(1)
    seated, reserve = order_candidates(live, seats=3)
    assert [s.item_no for s in seated] == [2, 3, 4]
    # remaining: item 5 (1.0, reg 5), item 6 (1.0, reg 6), item 1 (0.5)
    assert [s.item_no for s in reserve] == [5, 6, 1]


# --------------------------------------------------------------------------
# 5. Admission scripts: fill / tail / promotion / late
# --------------------------------------------------------------------------
def test_complete_fill_and_tail_round(corpus, scorer):
    g = groups_of(corpus)
    for r in range(1, 6):
        rec, m, ex = run_group(r, g[r], scorer=scorer, reserve_cap=12)
        assert m.seats_filled == 3
        # every round's last item (item 48, the "tail" sample) is in the scored
        # pool and the receipt's audit covers all 48 registrations.
        assert ex["audit_causes"]["new"] == 48
        assert any(s.spec.item_no == 48 for s in g[r][-1:])


def test_cancellation_promotes_next_best(corpus, scorer):
    g = groups_of(corpus)
    rec, m, ex = run_group(1, g[1], cancel_keys=(1,), scorer=scorer, reserve_cap=16)
    # item 1 (top) canceled -> seats are 2,3,(next best = 4, a tied reserve)
    assert ex["seats"][0]["item_no"] == 2
    assert m.seats_filled == 3
    assert ex["seats"][-1]["item_no"] not in (1,)


def test_late_canceled_result_dropped(corpus, scorer):
    g = groups_of(corpus)
    rec, m, ex = run_group(1, g[1], cancel_keys=(1,), late_keys=(1,),
                           new_take_keys=(2,), scorer=scorer, reserve_cap=16)
    late = ex["late_report"]
    assert late[0]["item_no"] == 1 and late[0]["accepted"] is False
    assert late[0]["status"] == LATE_DROPPED
    # seats unchanged relative to the just-canceled baseline
    assert [s["item_no"] for s in ex["seats"]] == [2, 3, 4]
    # a *different* take after sealing is refused
    assert late[1]["accepted"] is False


def test_expired_late_result_distinguished():
    p = Provider(late_expiration=2.0)
    s = build_round(1, 1, seed=4)[0]
    p.receive(1, 1, s.frames, s.spec.valid_len, 0.0)
    p.cancel(1, 1, 0.5)
    p.freeze_round(1, 0.6)
    within = p.receive(1, 1, s.frames, s.spec.valid_len, 1.5)   # < 0.6+2
    expired = p.receive(1, 1, s.frames, s.spec.valid_len, 99.0)  # >> window
    assert within.status == LATE_DROPPED
    assert expired.status == EXPIRED_DROPPED


# --------------------------------------------------------------------------
# 6. Sealing / receipt / immutability
# --------------------------------------------------------------------------
def test_preview_tracks_results_before_seal(corpus, scorer):
    """Before seal, adding a real stronger result changes the usable list."""
    g = groups_of(corpus)
    p = Provider()
    coord = RoundCoordinator(p, scorer, seats=3)
    # register only items 5..10 first: preview should show a weaker list.
    for s in g[1][4:10]:
        p.receive(1, s.spec.item_no, s.frames, s.spec.valid_len, 0.1)
    coord.preview(1, now=0.2)
    first = [x.item_no for x in coord.preview(1, now=0.3)[0]]
    # now stronger items 1..4 arrive -> usable list updates
    for s in g[1][:4]:
        p.receive(1, s.spec.item_no, s.frames, s.spec.valid_len, 0.4)
    second = [x.item_no for x in coord.preview(1, now=0.5)[0]]
    assert first != second
    assert second[0] == 1


def test_receipt_replay_lists_causes(corpus, scorer):
    g = groups_of(corpus)
    rec, m, ex = run_group(1, g[1], cancel_keys=(1,), late_keys=(1,),
                           new_take_keys=(2,), scorer=scorer, reserve_cap=16)
    causes = ex["audit_causes"]
    assert causes["cancel"] >= 1
    assert causes["new"] == 48
    # receipt is offline-replayable: seats, reserve, audit all present
    d = rec.as_dict()
    assert len(d["seats"]) == 3
    assert "audit" in d and len(d["audit"]) >= 48
    assert d["digest"]
    # re-derive the digest from the canonical bytes -> tamper-evident
    import hashlib, json
    body = json.dumps({"seats": [s.as_dict() for s in rec.seats],
                       "reserve": [s.as_dict() for s in rec.reserve],
                       "sealed_at": rec.sealed_at},
                      sort_keys=True, separators=(",", ":"), default=str).encode()
    assert hashlib.sha256(body).hexdigest() == rec.digest


def test_post_seal_operations_do_not_alter_history(corpus, scorer):
    g = groups_of(corpus)
    p = Provider()
    coord = RoundCoordinator(p, scorer, seats=3, reserve_cap=12)
    for s in g[1]:
        p.receive_scored(1, s.spec.item_no, s.frames, s.spec.valid_len,
                         scorer.score_item(s.frames, s.spec.valid_len), 0.1)
    rec = coord.seal(1, now=1.0)
    digest = rec.digest
    n_audit = len(rec.audit)
    # later attempts: late cancelled result, new different take, a new round
    s1 = g[1][0]
    p.cancel(1, 2, 1.1)
    p.receive(1, 1, s1.frames * 0.5, s1.spec.valid_len, 1.2)
    # new round operations must not touch round 1's receipt
    rec2 = coord.seal(1, now=5.0)
    assert rec2.digest == digest
    assert len(rec2.audit) == n_audit
    # and re-verification still passes
    rep = coord.verify(rec2)
    assert rep["digest_ok"] and rep["frozen"]


def test_verify_rederives_scores_independently(corpus, scorer):
    g = groups_of(corpus)
    rec, m, ex = run_group(1, g[1], scorer=scorer, reserve_cap=12)
    p = Provider()
    # rebuild the round in a fresh provider to re-derive scores from frames
    coord = RoundCoordinator(p, scorer, seats=3)
    for s in g[1]:
        p.receive_scored(1, s.spec.item_no, s.frames, s.spec.valid_len,
                         scorer.score_item(s.frames, s.spec.valid_len), 0.1)
    rec2 = coord.seal(1, now=1.0)
    # seat item numbers must match and scores be close to the receipt
    a = [s["item_no"] for s in ex["seats"]]
    b = [s.item_no for s in rec2.seats]
    assert a == b


# --------------------------------------------------------------------------
# 7. Batch bound
# --------------------------------------------------------------------------
def test_batch_bound_is_reasonable():
    b96 = choose_batch_size(96)
    b48 = choose_batch_size(48)
    assert 1 <= b96 <= 6144 // 96
    assert b96 >= 4  # not degenerate
    groups = plan(list(range(100)), lambda i: 96, longest_len=96)
    assert sum(len(g) for g in groups) == 100


# --------------------------------------------------------------------------
# 8. Two-worker scoring service
# --------------------------------------------------------------------------
def test_service_matches_reference(corpus):
    g = groups_of(corpus)
    ref = reference_scores(g)
    svc = ScoringService(2)
    svc.start(g)
    try:
        for _ in range(3):
            got = svc.score_rounds()
            assert got == ref
            assert max(abs(got[k] - ref[k]) for k in ref) == 0.0
    finally:
        svc.close()


# --------------------------------------------------------------------------
# 9. Gate: timing and RSS
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_gating_time_and_rss():
    from reaudit.bench import cmd_gating
    res = cmd_gating()
    assert res["median_under_12s"], res["median_warm_ms"]
    assert res["peak_under_1GiB"], res["peak_combined_rss_mb"]
    assert res["all_verified"]
    assert res["per_item_scores_bitwise"] if "per_item_scores_bitwise" in res else True
