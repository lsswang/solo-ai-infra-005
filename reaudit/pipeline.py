"""Admission, seating, and signing state machine.

Roles
-----
* **Provider** owns submission truth: the per-key submission history, the one
  live (current-registration) submission per key, cancellation, late/expired
  handling, and an append-only audit event log.
* **Coordinator** (``coordinator.py``) owns round builds, the ordering ->
  seats, sealing, and immutable receipts.  It asks the provider for the live
  candidates and scores them with the FP64 scorer.

Key rules encoded here
----------------------
* A *key* is ``(round_id, item_no)``.  At most one **live** submission per key
  at any instant, so a registration can never occupy two seats.
* Submissions are identified by ``content_digest`` = digest(frames bytes +
  declared valid length).  An *identical* re-submission of a non-live
  candidate (canceled or superseded) is a **late result** and is never
  re-admitted; it cannot revive a canceled sample nor displace the reserve
  sample that took over its seat.
* A *different* take for a key is a legitimate replacement.  Before sealing it
  supersedes the old live take; after sealing it is refused (the sealed round
  is not reopened by later takes).
* Lateness is measured against ``frozen_at + late_expiration``; the audit
  records whether a dropped late result was *within* the reservation window or
  *expired*, so the two cases are distinguishable.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

import torch

# Submission lifecycle -------------------------------------------------------
RECEIVED = "received"          # live, current registration
SUPERSEDED = "superseded"      # replaced by a later take of the same key
CANCELED = "canceled"          # explicitly withdrawn / pulled
PRUNED = "pruned"              # non-seated reserve freed by a memory-tight policy
LATE_DROPPED = "late_dropped"  # identical late result of a non-live candidate
EXPIRED_DROPPED = "expired_dropped"  # same, but past the reservation window

LIVE = (RECEIVED,)


def content_digest(frames: torch.Tensor, declared_valid: int) -> str:
    h = hashlib.sha256()
    h.update(str(declared_valid).encode())
    h.update(b"|")
    h.update(frames.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@dataclass
class Submission:
    sub_id: int
    round_id: int
    item_no: int
    frames: torch.Tensor
    declared_valid: int
    digest: str
    status: str = RECEIVED
    reg_seq: int = -1
    score: float | None = None
    note: str = ""

    @property
    def key(self) -> str:
        return f"R{self.round_id}-{self.item_no}"


@dataclass(frozen=True)
class Event:
    seq: int
    t: float
    kind: str        # new / replace / cancel / late_dropped / expired ...
    round_id: int
    item_no: int
    sub_id: int
    detail: str


@dataclass
class ReceiveOutcome:
    accepted: bool
    sub: Submission | None
    status: str
    reason: str


class Provider:
    """Thread-safe submission store.  No scoring; seats are the coordinator's."""

    def __init__(self, *, late_expiration: float = 2.0) -> None:
        self._lock = threading.RLock()
        self._subs: dict[int, Submission] = {}
        self._by_key: dict[str, list[int]] = {}
        self._live: dict[str, int] = {}
        self._events: list[Event] = []
        self._event_seq = 0
        self._sub_seq = 0
        self._reg_seq = 0
        self._frozen_at: dict[int, float] = {}
        self.late_expiration = late_expiration

    # -- helpers ---------------------------------------------------------
    def _emit(self, t: float, kind: str, sub: Submission, detail: str) -> None:
        self._event_seq += 1
        self._events.append(Event(self._event_seq, t, kind, sub.round_id,
                                  sub.item_no, sub.sub_id, detail))

    def is_frozen(self, round_id: int) -> bool:
        return round_id in self._frozen_at

    def freeze_round(self, round_id: int, now: float) -> None:
        with self._lock:
            self._frozen_at.setdefault(round_id, now)

    def freeze_time(self, round_id: int) -> float | None:
        return self._frozen_at.get(round_id)

    def all_events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def events_for_round(self, round_id: int) -> list[Event]:
        with self._lock:
            return [e for e in self._events if e.round_id == round_id]

    def live_submissions(self, round_id: int) -> list[Submission]:
        with self._lock:
            return [self._subs[sid] for sid in self._live.values()
                    if self._subs[sid].round_id == round_id and self._subs[sid].status == RECEIVED]

    def history(self, key: str) -> list[Submission]:
        with self._lock:
            return [self._subs[sid] for sid in self._by_key.get(key, [])]

    def get(self, sub_id: int) -> Submission | None:
        return self._subs.get(sub_id)

    # -- the admission decision -----------------------------------------
    def receive(self, round_id: int, item_no: int, frames: torch.Tensor,
                declared_valid: int, now: float, *, note: str = "") -> ReceiveOutcome:
        frames = frames.detach().to(torch.float64).clone()
        dig = content_digest(frames, declared_valid)
        key = f"R{round_id}-{item_no}"
        with self._lock:
            self._sub_seq += 1
            sub = Submission(self._sub_seq, round_id, item_no, frames,
                             declared_valid, dig, note=note)
            self._subs[sub.sub_id] = sub
            self._by_key.setdefault(key, []).append(sub.sub_id)

            prior = [self._subs[sid] for sid in self._by_key[key] if self._subs[sid].sub_id != sub.sub_id]
            live_id = self._live.get(key)

            # 1) Identical content already known -> a (late) re-result, never live.
            #    The "source" is the last take that actually owned the key
            #    (live / superseded / canceled); earlier late-drops are ignored.
            same = [p for p in prior if p.digest == dig]
            if same:
                sources = [p for p in same if p.status in (RECEIVED, SUPERSEDED, CANCELED)]
                src = sources[-1] if sources else same[-1]
                duplicate_of_live = src.sub_id == live_id
                if duplicate_of_live:
                    sub.status = LATE_DROPPED
                    why = "duplicate re-result of a live take, ignored"
                elif round_id in self._frozen_at:
                    frozen_at = self._frozen_at[round_id]
                    within = now <= frozen_at + self.late_expiration
                    if src.status == CANCELED:
                        sub.status = LATE_DROPPED if within else EXPIRED_DROPPED
                        why = ("late result of canceled sample dropped; reservation window "
                               + ("still open" if within else "expired"))
                    else:  # SUPERSEDED
                        sub.status = LATE_DROPPED if within else EXPIRED_DROPPED
                        why = ("late result of superseded take dropped; reservation window "
                               + ("still open" if within else "expired"))
                else:
                    sub.status = LATE_DROPPED
                    why = ("identical result of a %s sample, not re-admitted; "
                           "canceled is final" % src.status)
                self._emit(now, "late", sub, why)
                return ReceiveOutcome(False, sub, sub.status, why)

            # 2) Different take.
            if round_id in self._frozen_at:
                # Sealed round is closed to brand-new / replacement takes.
                sub.status = EXPIRED_DROPPED
                why = ("new take after sealing: refused; sealed round is not reopened "
                       "(resubmit as a new round)")
                self._emit(now, "late", sub, why)
                return ReceiveOutcome(False, sub, sub.status, why)

            if live_id is not None:
                old = self._subs[live_id]
                old.status = SUPERSEDED
                old.note = "replaced by a different take"
                self._emit(now, "replace", old,
                           f"superseded by take sub#{sub.sub_id}")
            self._reg_seq += 1
            sub.reg_seq = self._reg_seq
            self._live[key] = sub.sub_id
            kind = "new"
            if any(p.status == CANCELED for p in prior):
                kind = "new_after_cancel"
            self._emit(now, kind, sub,
                       note or ("accepted; previous take canceled" if kind == "new_after_cancel"
                                else "accepted"))
            return ReceiveOutcome(True, sub, sub.status, "accepted")

    # -- explicit cancellation ------------------------------------------
    def cancel(self, round_id: int, item_no: int, now: float, *, reason: str = "operator") -> ReceiveOutcome:
        key = f"R{round_id}-{item_no}"
        with self._lock:
            live_id = self._live.get(key)
            if live_id is None:
                return ReceiveOutcome(False, None, "not_live", "nothing live to cancel")
            sub = self._subs[live_id]
            sub.status = CANCELED
            sub.note = reason
            del self._live[key]
            self._emit(now, "cancel", sub, reason)
            return ReceiveOutcome(True, sub, CANCELED, reason)

    def score_of_key(self, round_id: int, item_no: int) -> tuple[float | None, int | None]:
        with self._lock:
            sid = self._live.get(f"R{round_id}-{item_no}")
            if sid is None:
                return None, None
            s = self._subs[sid]
            return s.score, s.reg_seq

    def prune_reserve(self, round_id: int, keep_sub_ids: set[int], now: float) -> int:
        """Memory-tight policy: free every live non-seated take's frames.

        Such a take can no longer be promoted into a freed seat; it is marked
        ``PRUNED`` and its frame buffer replaced by a zero-byte stub.  Returns
        the number of pruned takes.
        """
        pruned = 0
        with self._lock:
            for sid in list(self._live.values()):
                sub = self._subs[sid]
                if sub.round_id != round_id or sid in keep_sub_ids:
                    continue
                sub.status = PRUNED
                sub.frames = torch.zeros(0, dtype=sub.frames.dtype)
                self._emit(now, "prune", sub, "reserve freed by memory-tight policy")
                del self._live[sub.key]
                pruned += 1
        return pruned

    def set_score(self, sub_id: int, score: float) -> None:
        with self._lock:
            self._subs[sub_id].score = score

    def receive_scored(self, round_id: int, item_no: int, frames: torch.Tensor,
                       declared_valid: int, score: float, now: float) -> ReceiveOutcome:
        """Convenience: admit a take and attach its known score in one step."""
        out = self.receive(round_id, item_no, frames, declared_valid, now)
        if out.accepted and out.sub is not None:
            self.set_score(out.sub.sub_id, score)
        return out
