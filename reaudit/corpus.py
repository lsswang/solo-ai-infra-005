"""Synthetic voice-sample corpora: batches, rounds, and tie groups.

Item model
----------
Every sample is a run of frames (length drawn in ``[min_frames, max_frames]``)
plus a per-round fixed query timbre and fixed model weights (see scoring.py).
A sample's content is ``a_i * q + noise``; varying the coefficient ``a_i`` lays
out a stable, well-separated score gradient across item numbers, while the
frame count varies independently.  Invalid frames exist in the raw data but are
not declared valid and must not affect scoring.

Tie mode
--------
Same-score samples are produced under ``tie_mode="frames"``: the tied items
carry an *identical* valid-frame tensor (same bytes) so their score is
bit-identical, not merely within 1e-9.  This is what exercises the cross-worker
agreement and equal-score tie-break.  ``"amplitude"`` ties (merely equal up to
EPS) are offered as a secondary, softer mode.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from .scoring import FRAME_DIM, build_query


@dataclass(frozen=True)
class SampleSpec:
    round_id: int
    item_no: int          # 1-based registration number within the round
    valid_len: int        # declared-valid frames
    raw_len: int          # rows actually materialised (incl. undeclared tail)
    tie_tag: str | None = None   # items sharing a tag share identical frames


@dataclass
class Sample:
    spec: SampleSpec
    frames: torch.Tensor       # [raw_len, FRAME_DIM] FP64; rows >= valid_len are undeclared
    reg_seq: int = 0           # global registration order (tie-break key)

    @property
    def key(self) -> str:
        return f"R{self.spec.round_id}-{self.spec.item_no}"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.frames.detach().numpy().tobytes()).hexdigest()


def _noise(seed: int, n: int, scale: float) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, FRAME_DIM, generator=g, dtype=torch.float64) * scale


def build_round(round_id: int, n_items: int, *, seed: int,
                min_frames: int = 20, max_frames: int = 96,
                tie_mode: str | None = None, tie_items: tuple[int, ...] = (),
                tie_a: float = 1.87, tie_frames_len: int = 32,
                a_span: float = 2.0, noise_scale: float = 0.01,
                reg_offset: int = 0) -> list[Sample]:
    """Build one homogeneous round of ``n_items`` samples.

    ``a_i`` descends linearly from ``+a_span`` at item 1 to ``-a_span`` at item
    ``n_items`` so item 1 is the strongest sample.  When ``tie_mode`` is set and
    ``tie_items`` given, those items share one identical frame tensor.
    """
    q = build_query()
    span = 2.0 * a_span
    samples: list[Sample] = []
    tie_frames: torch.Tensor | None = None
    for idx, item_no in enumerate(range(1, n_items + 1)):
        g = torch.Generator().manual_seed(seed * 100003 + item_no)
        if item_no in tie_items and tie_mode == "frames":
            if tie_frames is None:
                # One canonical frame buffer; tied items reference identical bytes.
                tie_frames = (tie_a * q[None, :]
                              + _noise(seed * 7 + 31, tie_frames_len, 0.002))
            frames = tie_frames.clone()
            valid_len = tie_frames.shape[0]
        elif item_no in tie_items and tie_mode == "amplitude":
            v = tie_frames_len
            frames = (tie_a * q[None, :]
                      + _noise(seed * 11 + item_no, v, 0.002)
                      + (item_no * 2.0 ** -60))
            valid_len = v
        else:
            a = a_span - idx * (span / max(1, n_items - 1))
            v = int(torch.randint(min_frames, max_frames + 1, (1,), generator=g).item())
            frames = (a * q[None, :]
                      + _noise(seed * 101 + item_no, v, noise_scale))
            valid_len = v
        raw_len = valid_len + int(torch.randint(0, 8, (1,), generator=g).item())
        if raw_len > frames.shape[0]:
            pad = _noise(seed * 211 + item_no, raw_len - frames.shape[0], 50.0)
            frames = torch.cat([frames, pad], dim=0)
        samples.append(Sample(
            spec=SampleSpec(round_id=round_id, item_no=item_no, valid_len=valid_len,
                            raw_len=raw_len,
                            tie_tag=(f"R{round_id}-tie" if item_no in tie_items else None)),
            frames=frames,
            reg_seq=reg_offset + idx,
        ))
    return samples


def build_batch(n_rounds: int, n_items: int, *, seed: int = 2026,
                longest: int = 96, tie_rounds: int = 4,
                tie_items: tuple[int, ...] = (3, 4, 5, 6),
                tie_a: float = 1.87,
                min_frames: int = 20) -> list[Sample]:
    """Build the full bench corpus: ``n_rounds`` x ``n_items`` samples.

    The first ``tie_rounds`` rounds put identical frames on ``tie_items``
    (a deliberate last-seat tie); the remaining rounds are clean.
    """
    samples: list[Sample] = []
    for r in range(1, n_rounds + 1):
        tie_mode = "frames" if r <= tie_rounds else None
        samples.extend(build_round(
            r, n_items, seed=seed * 31 + r,
            min_frames=min_frames, max_frames=longest,
            tie_mode=tie_mode, tie_items=tie_items if r <= tie_rounds else (),
            tie_a=tie_a,
            reg_offset=len(samples),
        ))
    return samples


def split_rounds(n_rounds: int, n_workers: int) -> list[list[int]]:
    """Split round ids across workers (balanced contiguous chunks)."""
    ids = list(range(1, n_rounds + 1))
    return [ids[i::n_workers] for i in range(n_workers)]
