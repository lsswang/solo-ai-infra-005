"""Persistent two-worker scoring service.

The expensive part of a processing run on this machine is importing torch and
initialising the model, not the per-round work.  The service starts two worker
processes **once** (forked after torch is already loaded), keeps them alive
across repeated processings, and returns one score map per processing call.
The parent then does admission / seating / sealing / verification.  This is
what the "after two-worker warm-up, median of five processings" gate measures:
startup is excluded; the measured window is pre-processing -> signed receipt.

Workers are assigned whole rounds round-robin (a round shares one query/model).
On every processing the second worker takes its rounds in **reverse** order, so
scores produced by two differently-ordered workers must still agree exactly
with a single-process reference.  With the ``fork`` start method, per-round data
is inherited copy-on-write; only the small ``key -> float`` result crosses a
pipe (two messages per processing).
"""

from __future__ import annotations

import multiprocessing as mp

import torch

from .corpus import Sample
from .scoring import Scorer, build_query, build_weights


def _serve(buckets: dict[int, list[Sample]], reverse: bool, task_q, res_q) -> None:
    torch.set_num_threads(1)
    scorer = Scorer(build_weights(), build_query())
    while True:
        msg = task_q.get()
        if msg is None:
            break
        gen, rids = msg
        out: dict[str, float] = {}
        for rid in sorted(rids, reverse=reverse):
            items = buckets[rid]
            if reverse:
                items = items[::-1]
            vals = scorer.score_batch([(s.frames, s.spec.valid_len) for s in items])
            for s, v in zip(items, vals):
                out[s.key] = v
        res_q.put((gen, out))
    task_q.close()
    res_q.close()


class ScoringService:
    """Two long-lived forked workers reused across many processing calls."""

    def __init__(self, n_workers: int = 2) -> None:
        if n_workers != 2:
            raise ValueError("bench requires exactly two workers")
        self.n_workers = n_workers
        self.ctx = mp.get_context("fork")
        self.task_qs = [self.ctx.Queue() for _ in range(n_workers)]
        self.res_q = self.ctx.Queue()
        self.buckets: dict[int, dict[int, list[Sample]]] = [{}, {}]
        self.procs: list[mp.Process] = []

    def start(self, groups: dict[int, list[Sample]]) -> None:
        """Fork workers with their fixed round buckets (once)."""
        for idx, rid in enumerate(sorted(groups)):
            self.buckets[idx % self.n_workers][rid] = groups[rid]
        for w in range(self.n_workers):
            p = self.ctx.Process(
                target=_serve,
                args=(self.buckets[w], w == self.n_workers - 1, self.task_qs[w], self.res_q),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
        self._gen = 0

    def score_rounds(self) -> dict[str, float]:
        """One processing pass: both workers score their fixed buckets."""
        self._gen += 1
        gen = self._gen
        for w in range(self.n_workers):
            self.task_qs[w].put((gen, sorted(self.buckets[w])))
        scores: dict[str, float] = {}
        got = 0
        while got < self.n_workers:
            g, chunk = self.res_q.get()
            if g == gen:
                scores.update(chunk)
                got += 1
        return scores

    def close(self) -> None:
        for q in self.task_qs:
            q.put(None)
        for p in self.procs:
            p.join(timeout=10)


def reference_scores(groups: dict[int, list[Sample]]) -> dict[str, float]:
    scorer = Scorer(build_weights(), build_query())
    return {s.key: scorer.score_item(s.frames, s.spec.valid_len)
            for rid in sorted(groups) for s in groups[rid]}
