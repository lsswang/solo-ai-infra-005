"""Scoring runner: in-process or across two worker processes.

Cross-worker requirement: every item's score must be bit-identical whether it
was scored (a) on a single core, (b) inside a padded mixed-length batch, or
(c) on a *different* worker in reverse processing order.  This holds because
the score is reduced with ``math.fsum`` over per-frame logits, and per-frame
logits are a pure function of the frame rows.

Workers split whole rounds (a round's items share a query/model), so a provider
can claim "round R belongs to worker W".  The item order can be reversed to
prove the result does not depend on processing order.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import torch

from .batching import plan
from .corpus import Sample
from .scoring import Scorer, build_query, build_weights


@dataclass
class ScoreEntry:
    key: str
    score: float
    digest: str


def score_group_inprocess(samples: list[Sample], *, batch_size: int | None = None,
                          reverse: bool = False) -> dict[str, float]:
    """Score samples with padded mixed-length batches on one process.

    Returns ``key -> score``.  ``batch_size``/``reverse`` only alter packing and
    order; results are invariant.
    """
    scorer = Scorer(build_weights(), build_query())
    order = list(reversed(samples)) if reverse else list(samples)
    if batch_size is None:
        longest = max((s.spec.valid_len for s in order), default=1)
        bounds = plan(order, lambda s: s.spec.valid_len, longest_len=longest)
    else:
        bounds = [list(range(i, min(i + batch_size, len(order))))
                  for i in range(0, len(order), batch_size)]
    out: dict[str, float] = {}
    for group in bounds:
        items = [order[i] for i in group]
        scores = scorer.score_batch([(s.frames, s.spec.valid_len) for s in items])
        for s, sc in zip(items, scores):
            out[s.key] = sc
    return out


def _worker(conn, samples, reverse: bool) -> None:
    try:
        torch.set_num_threads(1)
        res = {k: (v,) for k, v in score_group_inprocess(samples, reverse=reverse).items()}
        conn.send(("ok", res))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        conn.send(("err", repr(exc)))
    finally:
        conn.close()


def score_across_workers(samples: list[Sample], n_workers: int = 2,
                         *, reverse: bool = False) -> dict[str, float]:
    """Score samples across ``n_workers`` processes partitioned by round.

    Rounds are distributed round-robin; the *last* worker processes its rounds
    in reverse item order, so results that agree with the in-process reference
    prove order-independence across the boundary.
    """
    if n_workers <= 1:
        return score_group_inprocess(samples, reverse=reverse)

    # Partition by round id.
    rounds = sorted({s.spec.round_id for s in samples})
    chunks: list[list[int]] = [[] for _ in range(n_workers)]
    for idx, r in enumerate(rounds):
        chunks[idx % n_workers].append(r)
    buckets: list[list[Sample]] = [[s for s in samples if s.spec.round_id in cs]
                                    for cs in chunks]

    ctx = mp.get_context("fork")   # torch already imported in parent -> cheap COW
    procs, conns = [], []
    for w, bucket in enumerate(buckets):
        recv, send = ctx.Pipe(duplex=False)
        # Force deterministic work order: the later worker runs in reverse.
        rev = reverse or (w == len(buckets) - 1)
        p = ctx.Process(target=_worker, args=(send, bucket, rev))
        p.start()
        send.close()
        procs.append(p)
        conns.append(recv)

    out: dict[str, float] = {}
    for p, conn in zip(procs, conns):
        status, payload = conn.recv()
        conn.close()
        if status != "ok":
            raise RuntimeError(f"worker failed: {payload}")
        out.update({k: v[0] for k, v in payload.items()})
    for p in procs:
        p.join()
    return out
