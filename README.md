# Re-audition admission & signing (语音样件复听签发)

A self-contained, CPU-only, synthetic-frame re-audition pipeline that decides
which voice samples occupy a fixed number of re-listening seats per round,
issues an immutable signed list (回执), and can later re-verify that exact list
plus the *why* of every change (new / replace / cancel / late).

Everything runs locally with `torch` (CPU) and synthetic frames — no audio
files, no GPU, no network.

## The problem, restated

* Samples within a round have ragged frame lengths and share one fixed query
  timbre. Only **declared-valid** frames may enter scoring.
* Reference = independent per-item FP64 inference with the same query and the
  same fixed weights. Every item's score must deviate at most `1e-9`; different
  legal samples must be distinguishable.
* Items are looked up by `(round, in-round number)`. The list sorts by score
  descending, ties broken by registration order, and **one current registration
  occupies at most one seat**.
* Must handle: complete fill, tail batches, equal-score items split across
  workers, a higher-scored sample canceled so a lower one promotes, and a
  **late result of an already-canceled sample** (which must not displace a
  still-listenable reserve).
* Before signing, the list may update with real results. After signing, a receipt
  must re-verify the confirmed list *and* the new/replace/cancel causes. Once a
  round is sealed, operations of a new round must not alter that history.
* Observed failure modes to guard: the same in-round number can carry different
  takes (replace vs. dupe), and a padded/mixed batch must not change a score.

## Design summary

| Concern | Where | Key idea |
|---|---|---|
| Scoring | `reaudit/scoring.py` | FP64 MLP+tanh-query dot-product head; mean over **declared** frames; order-invariant `math.fsum` reduction |
| Corpora | `reaudit/corpus.py` | ragged synthetic frames; tie groups share **byte-identical** frames at the last-seat boundary |
| Batch bound | `reaudit/batching.py` | knee of the measured cost curve, capped by a padded-frame budget; batch size affects throughput only |
| Runners | `reaudit/runner.py`, `reaudit/daemon.py` | padded mixed batches, 2 forked workers, later worker reverses order |
| Admission | `reaudit/pipeline.py` | one live submission per key; replace before seal; late/expired results dropped; append-only audit |
| Seats + seal | `reaudit/coordinator.py` | score-desc/reg-asc ordering, preview, sealed receipts with re-verification |
| End-to-end | `reaudit/orchestrator.py` | `run_group` (one round) and `process_batch` (all rounds from pre-computed scores) |
| Bench / proof | `reaudit/bench.py` | measure, equivalence, tie, admission, compare, gating |

### Why scores are batch/worker invariant

Per-frame logits `f = <head(tanh(xW1+b1)W2+b2), query_emb>` are a pure function
of that frame's rows. The item score is `fsum(frames[:valid]) / valid`. Because
`math.fsum` is correctly rounded and commutative:

* **padding** rows are never read → a padded mixed batch equals the standalone
  item bit-for-bit;
* **worker order** and **batch packing** only permute the summation → identical.

The naive alternative — mean-pooling over the padded length — is *not*
invariant and would silently corrupt ties and seats; `tests/test_all.py` keeps a
regression guard for it.

### Admission semantics (the subtle ones)

* **Replace vs. dupe.** A *different* take for a key, received before sealing,
  supersedes the old live take (`SUPERSEDED`); the key still owns one seat. After
  sealing, any new take is refused — a sealed round is not reopened.
* **Late canceled result.** An *identical* re-send of a canceled/superseded
  take is never re-admitted (`LATE_DROPPED` if within `frozen_at +
  late_expiration`, else `EXPIRED_DROPPED`). It cannot revive the canceled sample
  nor bump the reserve that promoted into its seat.
* **One registration, one seat.** The provider holds one live submission per key
  at all times, so the coordinator can never seat a key twice.

### Two designs, one rubric

Both are exercised over the **same** corpus and cancellation/late script and
compared on the same metrics (`first_usable_ms`, `pre_seal_wait_ms`,
`retained_state_bytes`, `seats_filled`):

* `retain` — keep a bounded reserve so pre-seal cancellations promote the
  next-best sample; the list stays full (larger retained state).
* `drop` — memory-tight: prune non-seated reserves before sealing. Much smaller
  state, but a cancellation leaves an empty seat (no promotion).

## Run it

```bash
# full proof: all sub-experiments, writes bench/artifacts/*.json
python3 -m reaudit.bench all          # or one: measure|equivalence|tie|admission|compare|gating

# independent test suite (re-derives every claim; includes the slow gate)
python3 -m pytest tests/test_all.py -q
```

## Measured results (this machine: 1 CPU core, torch 2.7.1+cpu)

Backed by the JSON artifacts under `bench/artifacts/` (regenerate with the
commands above). Representative run:

* **Score accuracy.** Max `|score - independent FP64 reference|` =
  `6.7e-16` over all 3072 items (bound `1e-9`). Distinct legal samples all get
  distinct scores.
* **Invariance.** Per-item vs. mixed-batch and per-item vs. two reversed
  workers: **max diff `0.0`** (bitwise) in both cases, over 3072 items.
* **Ties.** 4 rounds carry byte-identical last-seat ties; each consumes exactly
  **one** seat (the earliest registration wins), the rest sit in reserve, and
  the nearest non-tied sample differs by `>2e-9` (`bench/artifacts/ties.json`).
* **Design comparison (same script, 16 rounds):**

  | design | seats filled | retained state | empty-seat rounds |
  |---|---|---|---|
  | retain | 3.0 / round | ~360 KB | 0 |
  | drop | 2.0 / round | ~14 KB | 16 |

* **Gate.** Two persistent workers warmed; **median of 5 warm processings =
  0.14–3.1 s** (build + score + seats + sign + verify over 64 rounds × 48 items),
  well under 12 s; **peak combined RSS ≈ 0.6 GiB**, under 1 GiB. All receipts
  re-verified on every processing.

(Exact numbers vary slightly per run; the tools assert the bounds `≤12 s` and
`≤1 GiB` and fail the suite if violated.)

## Corpus shape

64 rounds × 48 samples, valid lengths 20–96 frames (16-dim), three seats/round.
The first four rounds put an identical-frame group (in-round numbers 3–6) at the
3rd-seat boundary so an equal-score tie straddles the last seat. `process_batch`
streams registrations, previews mid-stream, cancels item 1 before sealing (to
force promotion), then sends a late identical result of item 1 after sealing
(which must be dropped).

## Notes / limits

* Latency lives mostly in one-time torch/model import, so the gate warms the
  persistent workers and times *processing* (build → receipt), the window the
  spec calls out.
* The reduce is `math.fsum` in Python (exact, order-invariant) rather than a
  torch batched `sum`; that is what makes cross-batch/cross-worker scores
  bit-identical. Throughput is unaffected at this scale.
* Seats/ordering, receipt digest, and audit are pure Python and independent of
  the scoring backend.
