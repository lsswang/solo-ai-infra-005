"""Scoring kernel for voice-sample re-audition.

Design invariants (all pinned down empirically by ``reaudit.bench`` and
``tests/test_all.py``):

* The model is a small fixed-weight MLP + tanh query encoder with a dot-product
  head.  Inference runs in FP64 with ``torch.set_num_threads(1)``.
* A declared-valid frame contributes a frame score ``f = <head(hidden(x)), query>``;
  an item's score is the mean of exactly its declared-valid frames.
* The per-frame logits are a pure function of the frame's own rows, but the
  *summation order* of a batched reduction is not order-invariant.  To keep a
  score bit-identical no matter which batch shape, worker, or pad length it was
  produced under, the mean is formed with an order-invariant exact summation
  (``math.fsum``) over the frame logits.  ``fsum`` is correctly rounded and
  commutative, so permuting/re-batching frames never changes the result.
* Invalid (undeclared or padded) frames are excluded from the mean, never
  multiplied by a mask in the reduction -- a padded batch therefore scores
  exactly like the standalone item.
"""

from __future__ import annotations

import math

import torch

# Fixed, frozen model dimensions.  These never vary at runtime.
FRAME_DIM = 16
HIDDEN_DIM = 32
HEAD_DIM = 16

# Burned-in weights (deterministic seed; committed so every process agrees).
WEIGHTS_SEED = 777
QUERY_SEED = 55


def build_weights() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(WEIGHTS_SEED)
    return {
        "W1": torch.randn(FRAME_DIM, HIDDEN_DIM, generator=g, dtype=torch.float64) / math.sqrt(FRAME_DIM),
        "b1": torch.zeros(HIDDEN_DIM, dtype=torch.float64),
        "W2": torch.randn(HIDDEN_DIM, HEAD_DIM, generator=g, dtype=torch.float64) / math.sqrt(HIDDEN_DIM),
        "b2": torch.zeros(HEAD_DIM, dtype=torch.float64),
    }


def build_query() -> torch.Tensor:
    g = torch.Generator().manual_seed(QUERY_SEED)
    q = torch.randn(FRAME_DIM, generator=g, dtype=torch.float64)
    return q / q.norm()


def encode_query(weights: dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    """Post-head embedding of the fixed query timbre (FP64)."""
    with torch.no_grad():
        return torch.tanh(query @ weights["W1"] + weights["b1"]) @ weights["W2"] + weights["b2"]


class Scorer:
    """Stateless FP64 scorer.  One instance per process."""

    def __init__(self, weights: dict[str, torch.Tensor], query: torch.Tensor) -> None:
        self.weights = weights
        self.query_embed = encode_query(weights, query)
        # Single thread so the frame-logit reduction is reproducible.
        torch.set_num_threads(1)

    def frame_logits(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames`` is ``[N, FRAME_DIM]`` FP64 -> ``[N]`` FP64 frame scores."""
        if frames.numel() == 0:
            return torch.zeros(0, dtype=torch.float64)
        w = self.weights
        with torch.no_grad():
            hidden = torch.tanh(frames @ w["W1"] + w["b1"])
            head = hidden @ w["W2"] + w["b2"]
            return head @ self.query_embed

    def score_item(self, frames: torch.Tensor, valid_len: int) -> float:
        """Mean over exactly ``valid_len`` frames, FP64, order-invariant.

        ``frames`` may carry extra trailing (pad) rows; only the first
        ``valid_len`` are declared valid and contribute.
        """
        if valid_len <= 0:
            raise ValueError("an item must declare at least one valid frame")
        if frames.shape[0] < valid_len:
            raise ValueError("fewer frame rows than declared valid length")
        logits = self.frame_logits(frames[:valid_len])
        # math.fsum is correctly rounded and commutative -> the mean is
        # independent of batch padding, packing, and worker assignment.
        return math.fsum(logits.tolist()) / float(valid_len)

    def score_batch(self, batch: list[tuple[torch.Tensor, int]]) -> list[float]:
        """Score several items in one padded forward pass.

        Padding rows and undeclared rows are never read by the reduction, so
        the returned scores equal ``score_item`` bit-for-bit.  Batching only
        changes wall-clock, never the result.
        """
        if not batch:
            return []
        max_v = max(v for _, v in batch)
        n = len(batch)
        padded = torch.zeros(n, max_v, FRAME_DIM, dtype=torch.float64)
        for i, (frames, v) in enumerate(batch):
            padded[i, :v] = frames[:v]
        logits = self.frame_logits(padded.reshape(-1, FRAME_DIM)).reshape(n, max_v)
        out = []
        for i, (_, v) in enumerate(batch):
            out.append(math.fsum(logits[i, :v].tolist()) / float(v))
        return out


def make_scorer() -> Scorer:
    return Scorer(build_weights(), build_query())


def independent_reference(frames: torch.Tensor, query: torch.Tensor,
                          weights: dict[str, torch.Tensor], valid_len: int) -> float:
    """Standalone per-item FP64 reference (no batching, numpy fsum).

    Deliberately written along a separate path (fresh numpy reduction, no
    shared Scorer state) so the 1e-9 gate in the tests compares two
    independent implementations rather than one implementation against itself.
    """
    import numpy as np

    x = frames[:valid_len].detach().to(torch.float64)
    with torch.no_grad():
        hidden = torch.tanh(x @ weights["W1"] + weights["b1"])
        head = hidden @ weights["W2"] + weights["b2"]
        qe = torch.tanh(query @ weights["W1"] + weights["b1"]) @ weights["W2"] + weights["b2"]
        logits = (head @ qe).numpy()
    return float(np.sum(logits, dtype=np.float64)) / float(valid_len)
