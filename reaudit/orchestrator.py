"""End-to-end orchestration: build -> score -> preview -> seal -> verify.

One call runs the whole re-audition pipeline for a set of round *groups* and
returns timing, the confirmed list, candidate retention, and audit artifacts.
Two admission designs are supported so they can be compared on one rubric:

``retain``
    Retain a bounded reserve of non-seated candidates so a cancellation before
    sealing promotes the next-best sample.  Larger retained state, but the
    confirmed list keeps all ``seats`` filled.

``drop``
    Memory-tight: prune non-seated reserve frames before sealing (simulating a
    constrained-retention design).  Smaller retained state, but a cancellation
    before sealing can leave a seat empty / promote nothing.  This is the
    tradeoff the benchmark quantifies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .coordinator import Receipt, RoundCoordinator
from .corpus import Sample
from .pipeline import Provider
from .scoring import Scorer, make_scorer


@dataclass
class RunMetrics:
    first_usable_ms: float
    pre_seal_wait_ms: float
    retained_state_bytes: int
    total_ms: float
    seats_filled: int
    design: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _retained_bytes(provider: Provider, round_id: int, design: str, reserve_cap: int | None) -> int:
    """Bytes of candidate frame state the design still holds for this round.

    Polls the provider directly, so a ``drop`` design reports its real footprint
    after pruning (only the seated takes remain).
    """
    live = provider.live_submissions(round_id)
    return sum(s.frames.numel() * s.frames.element_size() for s in live)


def process_batch(groups: dict[int, "Sample"], scores: dict[str, float], *,
                  seats: int = 3, design: str = "retain", reserve_cap: int = 12,
                  late_expiration: float = 2.0, cancel_keys: tuple[int, ...] = (1,),
                  late_keys: tuple[int, ...] = (1,), verify: bool = True,
                  scorer: Scorer | None = None) -> dict:
    """Admission -> seating -> sealing -> verification over all rounds given
    pre-computed scores (typically from the two-worker service).

    Returns aggregate timing and per-round receipts/reports.  This is the
    measured body of the processing gate: pre-processing plus scoring happen
    before the call; everything from admission on is timed here.
    """
    scorer = scorer or make_scorer()
    t0 = time.perf_counter()
    results = []
    total_seats = 0
    for rid in sorted(groups):
        samples = groups[rid]
        provider = Provider(late_expiration=late_expiration)
        coord = RoundCoordinator(provider, scorer, seats=seats, reserve_cap=reserve_cap)
        n = len(samples)
        first_usable_t = None
        for i, s in enumerate(samples):
            t = (i + 1) * 0.9 / n
            out = provider.receive_scored(rid, s.spec.item_no, s.frames,
                                          s.spec.valid_len, scores[s.key], t)
            if not out.accepted:
                raise AssertionError(f"registration refused: {out.reason}")
            if (i + 1) % max(1, n // 8) == 0 or i == n - 1:
                coord.preview(rid, now=t)
                if rid in coord.first_usable_at and first_usable_t is None:
                    first_usable_t = t
        # memory-tight design prunes reserve before cancellation.
        if design == "drop":
            seated, _ = coord.preview(rid, now=0.9)
            provider.prune_reserve(rid, {s.sub_id for s in seated}, 0.9)
        for item_no in cancel_keys:
            provider.cancel(rid, item_no, 0.91, reason="pre-seal withdrawal")
        coord.preview(rid, now=0.92)
        receipt = coord.seal(rid, now=1.0, first_usable_at=first_usable_t)
        # late identical result of the canceled sample arrives after seal.
        for item_no in late_keys:
            s = next(x for x in samples if x.spec.item_no == item_no)
            out = provider.receive(rid, item_no, s.frames, s.spec.valid_len, 1.0 + late_expiration * 0.5)
            assert not out.accepted, "late canceled result was re-admitted"
        report = coord.verify(receipt) if verify else {}
        total_seats += len([s for s in receipt.seats if s.sub_id is not None])
        results.append({"round": rid, "receipt": receipt, "report": report})
    total_ms = (time.perf_counter() - t0) * 1e3
    return {"rounds": results, "total_seats": total_seats, "total_ms": total_ms,
            "n_rounds": len(groups)}


def run_group(round_id: int, samples: list[Sample], *, seats: int = 3, design: str = "retain",
              reserve_cap: int = 12, late_expiration: float = 2.0,
              cancel_keys: tuple[int, ...] = (), late_keys: tuple[int, ...] = (),
              new_take_keys: tuple[int, ...] = (), with_verify: bool = True,
              scorer: Scorer | None = None) -> tuple[Receipt, RunMetrics, dict]:
    """Run one round end-to-end with a cancellation/late-result script.

    Timeline (synthetic seconds, monotonic within the run):
      * results arrive over ``[0, arrival_span]``;
      * ``cancel_keys`` are canceled at ``arrival_span``; a follow-up preview
        happens right after to expose promotion;
      * ``late_keys`` re-send the *identical canceled* frames after sealing
        (half of them within the reservation window, half expired);
      * ``new_take_keys`` send a *different* take after sealing (must be refused);
      * then seal + verify.
    """
    scorer = scorer or make_scorer()
    provider = Provider(late_expiration=late_expiration)
    coord = RoundCoordinator(provider, scorer, seats=seats, reserve_cap=reserve_cap)
    t0 = time.perf_counter()
    rounds = list(samples)
    n = len(rounds)

    # ---- ingest + score + preview (results stream in) ----
    BY = {s.spec.item_no: s for s in rounds}
    order = sorted(BY)
    arrival_span = 0.9
    first_usable_s = None
    for i, item_no in enumerate(order):
        s = BY[item_no]
        t = (i + 1) * arrival_span / n
        provider.receive(round_id, item_no, s.frames, s.spec.valid_len, t)
        if (i + 1) % max(1, n // 8) == 0 or i == n - 1:
            coord.preview(round_id, now=t)
            if round_id in coord.first_usable_at and first_usable_s is None:
                first_usable_s = t

    # ---- memory-tight design: prune reserve before any cancellation ----
    if design == "drop":
        seated, _ = coord.preview(round_id, now=arrival_span)
        keep = {s.sub_id for s in seated}
        provider.prune_reserve(round_id, keep, arrival_span)

    pre_seal_wait_start = time.perf_counter()

    # ---- pre-seal cancellations: promotion must happen ----
    cancel_t = arrival_span + 1e-3
    for item_no in cancel_keys:
        provider.cancel(round_id, item_no, cancel_t, reason="pre-seal withdrawal")
    # a preview right after cancellation promotes the next-best reserve.
    coord.preview(round_id, now=cancel_t)

    # ---- seal ----
    seal_t = arrival_span + 0.1
    pre_seal_wait_ms = (time.perf_counter() - pre_seal_wait_start) * 1e3
    receipt = coord.seal(round_id, now=seal_t,
                         first_usable_at=(first_usable_s if first_usable_s is not None else None))

    # ---- after seal: late results of canceled samples & new takes ----
    late_report = []
    for j, item_no in enumerate(late_keys):
        s = BY[item_no]
        # half within window (seal+expiration), half past it
        late_t = seal_t + (late_expiration * 0.5 if j % 2 == 0 else late_expiration * 2.0)
        out = provider.receive(round_id, item_no, s.frames, s.spec.valid_len, late_t)
        late_report.append({"item_no": item_no, "accepted": out.accepted,
                            "status": out.status, "reason": out.reason})
    for item_no in new_take_keys:
        s = BY[item_no]
        alt = s.frames.clone()
        alt = alt * 0.5  # different content
        out = provider.receive(round_id, item_no, alt, s.spec.valid_len,
                               seal_t + late_expiration * 0.3)
        late_report.append({"item_no": item_no, "accepted": out.accepted,
                            "status": out.status, "reason": out.reason})

    verify = coord.verify(receipt) if with_verify else {}

    # ---- metrics ----
    retained = _retained_bytes(provider, round_id, design, reserve_cap)
    total_ms = (time.perf_counter() - t0) * 1e3
    seats_filled = len([s for s in receipt.seats if s.sub_id is not None])
    metrics = RunMetrics(
        first_usable_ms=(first_usable_s or 0.0) * 1e3,
        pre_seal_wait_ms=pre_seal_wait_ms,
        retained_state_bytes=retained,
        total_ms=total_ms,
        seats_filled=seats_filled,
        design=design,
    )
    extra = {"seats": [s.as_dict() for s in receipt.seats],
             "reserve_top": [{"item_no": s.item_no, "score": s.score} for s in receipt.reserve[:5]],
             "late_report": late_report,
             "audit_causes": verify.get("causes"),
             "digest_ok": verify.get("digest_ok"),
             "seats_ok": verify.get("seats_ok"),
             "score_ok": verify.get("score_ok"),
             "receipt_digest": receipt.digest}
    return receipt, metrics, extra
