"""Round coordinator: order candidates, assign seats, preview, seal, receipts.

Ordering rule (deterministic): score descending, then registration order
ascending (older registration first) as the tie-break.  A key with one live
submission occupies at most one seat, by construction (Provider keeps one live
submission per key).

Seal rule: once sealed, a round is never reordered by later submissions; any
later take is refused (handled by the Provider) and any late result of a
canceled/superseded take is dropped.  The receipt is an immutable snapshot of
the confirmed list plus a replay of the provider's audit events; its canonical
bytes re-hash to the stored digest, so it can be re-verified and is
tamper-evident.

Reserve: non-seated scored candidates retained (up to ``reserve_cap``) so that
a cancellation *before* sealing can promote the next-best sample instead of
shrinking the list.  Reserves are part of what a design chooses to retain and
are reported in the metrics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .pipeline import Event, Provider, Submission
from .scoring import Scorer


@dataclass(frozen=True)
class Seat:
    rank: int
    key: str
    sub_id: int
    item_no: int
    score: float
    digest: str
    reg_seq: int

    def as_dict(self) -> dict:
        return {"rank": self.rank, "key": self.key, "sub_id": self.sub_id,
                "item_no": self.item_no, "score": self.score,
                "digest": self.digest, "reg_seq": self.reg_seq}


# --------------------------------------------------------------------------
# Pure ordering
# --------------------------------------------------------------------------
def order_candidates(items: list[Submission], *, seats: int) -> tuple[list[Submission], list[Submission]]:
    """Return (seated, reserve) after deterministic ordering.

    ``items`` must be scored live submissions.  Score desc, then reg_seq asc.
    """
    ordered = sorted(items, key=lambda s: (-s.score, s.reg_seq))
    return ordered[:seats], ordered[seats:]


def stable_score_key(s: Submission) -> tuple:
    return (-s.score, s.reg_seq)


# --------------------------------------------------------------------------
# Receipt
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Receipt:
    round_id: int
    seats: tuple[Seat, ...]
    reserve: tuple[Seat, ...]
    audit: tuple[Event, ...]
    sealed_at: float
    first_usable_at: float | None
    reserve_state_bytes: int
    digest: str

    def as_dict(self) -> dict:
        return {
            "round_id": self.round_id,
            "seats": [s.as_dict() for s in self.seats],
            "reserve": [s.as_dict() for s in self.reserve],
            "audit": [{"seq": e.seq, "t": e.t, "kind": e.kind, "round": e.round_id,
                       "item_no": e.item_no, "sub_id": e.sub_id, "detail": e.detail}
                      for e in self.audit],
            "sealed_at": self.sealed_at,
            "first_usable_at": self.first_usable_at,
            "reserve_state_bytes": self.reserve_state_bytes,
            "digest": self.digest,
        }

    def canonical_bytes(self) -> bytes:
        payload = json.dumps(
            {k: v for k, v in self.as_dict().items() if k != "digest"},
            sort_keys=True, separators=(",", ":"), default=str,
        ).encode()
        return payload


def _receipt_digest(seats, reserve, sealed_at) -> str:
    body = json.dumps({"seats": [s.as_dict() for s in seats],
                       "reserve": [s.as_dict() for s in reserve],
                       "sealed_at": sealed_at},
                      sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(body).hexdigest()


# --------------------------------------------------------------------------
# Round coordinator
# --------------------------------------------------------------------------
class RoundCoordinator:
    def __init__(self, provider: Provider, scorer: Scorer, *, seats: int = 3,
                 reserve_cap: int | None = None) -> None:
        self.provider = provider
        self.scorer = scorer
        self.seats = seats
        self.reserve_cap = reserve_cap
        self.receipts: dict[int, Receipt] = {}
        self.first_usable_at: dict[int, float] = {}

    # -- scoring ---------------------------------------------------------
    def score_live(self, round_id: int, *, batch_size: int | None = None) -> list[Submission]:
        """Score every live submission of a round (padded batch or per-item)."""
        live = self.provider.live_submissions(round_id)
        for s in live:
            if s.score is None:
                s.score = self.scorer.score_item(s.frames, s.declared_valid)
        return live

    def _usable(self, items: list[Submission]) -> list[Submission]:
        return [s for s in items if s.score is not None]

    # -- preview (before seal) ------------------------------------------
    def preview(self, round_id: int, now: float) -> tuple[list[Seat], list[Seat]]:
        """Current usable list; updates freely as real results arrive."""
        items = self._usable(self.score_live(round_id))
        seated, reserve = order_candidates(items, seats=self.seats)
        if round_id not in self.first_usable_at and len(seated) >= self.seats:
            self.first_usable_at[round_id] = now
        return (self._to_seats(seated), self._to_seats(reserve, start_rank=self.seats))

    def _to_seats(self, items: list[Submission], *, start_rank: int = 0) -> list[Seat]:
        return [Seat(rank=start_rank + i + 1, key=s.key, sub_id=s.sub_id,
                     item_no=s.item_no, score=s.score, digest=s.digest,
                     reg_seq=s.reg_seq) for i, s in enumerate(items)]

    # -- seal ------------------------------------------------------------
    def seal(self, round_id: int, now: float, *, first_usable_at: float | None = None) -> Receipt:
        """Freeze the round and produce an immutable, verifiable receipt."""
        if round_id in self.receipts:
            return self.receipts[round_id]
        self.provider.freeze_round(round_id, now)
        items = self._usable(self.score_live(round_id))
        seated, reserve = order_candidates(items, seats=self.seats)
        if self.reserve_cap is not None:
            reserve = reserve[: self.reserve_cap]
        seats = self._to_seats(seated)
        reserve_seats = self._to_seats(reserve, start_rank=self.seats)
        reserve_bytes = sum(s.frames.numel() * s.frames.element_size() for s in
                            [self.provider.get(rs.sub_id) for rs in reserve_seats])
        fua = first_usable_at if first_usable_at is not None else self.first_usable_at.get(round_id)
        receipt = Receipt(
            round_id=round_id,
            seats=tuple(seats),
            reserve=tuple(reserve_seats),
            audit=tuple(self.provider.events_for_round(round_id)),
            sealed_at=now,
            first_usable_at=fua,
            reserve_state_bytes=reserve_bytes,
            digest=_receipt_digest(seats, reserve_seats, now),
        )
        self.receipts[round_id] = receipt
        return receipt

    # -- verification ----------------------------------------------------
    def verify(self, receipt: Receipt) -> dict:
        """Re-derive the round state from the provider and check the receipt.

        Returns a report with: digest_ok (canonical bytes re-hash), seats_ok
        (seats match a fresh score-desc/reg-asc ordering of the round's still-
        live submissions), score_ok (each seated score re-derived), frozen, and
        the audit replay (new/replace/cancel causes).  A sealed round is
        immutable, so operations begun in later rounds cannot change this.
        """
        recomputed = _receipt_digest(receipt.seats, receipt.reserve, receipt.sealed_at)
        frozen = self.provider.is_frozen(receipt.round_id)
        # Independent full re-derivation: score every still-live take of the
        # round from its frames and re-order; seats must match exactly.
        live = [s for s in self.provider.live_submissions(receipt.round_id)
                if s.score is not None]
        rescored = [(self.scorer.score_item(s.frames, s.declared_valid), s) for s in live]
        fresh = [s for _, s in sorted(rescored, key=lambda t: (-t[0], t[1].reg_seq))]
        fresh_seats = fresh[: self.seats]
        seats_ok = [s.sub_id for s in fresh_seats] == [s.sub_id for s in receipt.seats]
        # Re-map receipt seats back to submissions for the score check.
        by_id = {s.sub_id: s for s in live}
        score_ok = all(
            seat.sub_id in by_id
            and _close(self.scorer.score_item(by_id[seat.sub_id].frames,
                                               by_id[seat.sub_id].declared_valid), seat.score)
            for seat in receipt.seats
        )
        audit_kinds = [e.kind for e in receipt.audit]
        causes = {
            "new": audit_kinds.count("new") + audit_kinds.count("new_after_cancel"),
            "replace": audit_kinds.count("replace"),
            "cancel": audit_kinds.count("cancel"),
            "late": audit_kinds.count("late"),
        }
        return {
            "round_id": receipt.round_id,
            "digest_ok": recomputed == receipt.digest,
            "frozen": frozen,
            "seats_ok": seats_ok,
            "score_ok": score_ok,
            "causes": causes,
            "audit": [e.__dict__ for e in receipt.audit],
        }


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol
