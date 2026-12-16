# mbo-order-book-reconstruction-and-feed-parity

Order-book reconstruction from market-by-order (MBO) data and a set of audits that measure whether two market-data feeds describe the same market. I built it to answer one question before trusting any backtest: features computed on the historical feed (Databento MBO) and features computed live on the broker feed (Rithmic, depth-by-order plus order-book messages) for the same NQ futures session, do they agree?

## What it is

Three parts, written at different times in spring 2026:

- `rithmicizer/` normalises both feeds into one canonical event schema and builds books from them:
  - `src/canonical/rithmic_dbo_event_builder.py`: a per-order book (`_DboOrderBook`) driven by depth-by-order add/modify/delete deltas, keyed by exchange order id.
  - `src/canonical/level_book.py`: a per-price-level book (`_LevelOrderBook`, `SortedDict` per side, each level `(total_size, n_orders)`) driven by the broker's order-book messages (solo/begin/middle/end, snapshot image, clear). I wrote it after an audit showed that the depth-by-order-only reconstruction missed 63% of the relevant records and produced a crossed book.
  - `src/canonical/rithmic_dbo_streaming.py`: a streaming reader of the raw capture files (length-prefixed protobuf frames in zstd) with per-bucket feature aggregation and bounded memory.
  - `src/canonical/databento_builder.py`, `rithmic_builder.py`, `book_builder.py`, `schema.py`: the canonical schema and the builders for the historical feed and for the earlier trade/BBO-only broker capture.
  - `src/compare/`: the parity audits: quote alignment, trade alignment, trade coordinate system (timestamp source, lag, price key, side), lag drift, trade partition inference, fill-stream parity, order-event parity, pre-trade BBO reconstruction, effective-spread variants, raw field coverage of the broker's messages.
  - `scripts/01` to `27`: numbered command-line runners for each build and audit step.
- `feed_audit/`: the first one-day audit (top-5 book state matched within 1 ms, and a "transport" test of whether features keep their correlation and predictive sign across feeds), with its result summaries.
- `armored_v5/`: a later, typed (`mypy --strict`) feed layer: adapters for both feeds into one `CanonicalMarketEvent`, a stream-friendly parity validator with fixed acceptance gates, a degradation model that makes historical data look structurally like the live feed, a calibrator that fits that model from paired captures, and a training-time perturbation layer (micro-jitter, message coalescing, sequence masking). Only this feed layer of a larger planned system was built.

## Architecture

There is no learned model here. The parts are:

- Book state machines: per-order (order id to side, price, size, priority) and per-level (price to size and order count), both with best bid/ask, size at best and top-N level reads, snapshot and reset handling, and a validity flag after a clear.
- Canonical event schema (`rithmicizer/src/canonical/schema.py`, `armored_v5/v5/feed/canonical_schema.py`) with exchange and receive timestamps, so lag can be measured per feed.
- Parity metrics: exact and tolerance matches of book levels, Pearson correlation of per-bucket counts and volumes, mid and spread differences, receive-minus-event lag distributions, and information-coefficient preservation of features across feeds.
- Inputs: Databento `.dbn` MBO files, broker capture files (`.pb.zst`) or earlier parquet extracts of them. None are included.

## What I ran and what happened

All results are for NQ futures sessions in April and May 2026.

- **First audit, 15 April (`feed_audit/parity_summary.txt`).** Top-5 book state at 1 ms: price matched exactly in 6.1% of 432,914 joined snapshots and size in 0.003%, against gates of 95% and 90%. Verdict: feeds divergent. The transport audit (`feed_audit/transport_audit_summary.md`) found 0 of 7 order-flow features passing the pre-registered gate (cross-feed Pearson at least 0.7 at 1 s bars and IC preserved within 30%); one was gray. Correlations rose with smoothing (for example a cancel feature from 0.46 at 1 s to 0.91 at 30 s). The conclusion at the time was that adapting a model from historical data to the live broker feed was not feasible on this evidence.
- **Part of that divergence was my own reconstruction.** The depth-by-order-only book missed most order-book records and crossed; the level book (`level_book.py`) fixed that. As of 22 April the post-warmup book validity was still not good enough, so depth features stayed unsolved.
- **Order-event parity, 15 April (`rithmicizer/reports/order_event_parity_summary.csv`).** Counts of adds, modifies and deletes correlate about 0.65 across feeds at 1 s buckets, about 0.97 at 5 s and about 0.998 at 30 s. Signed trade volume correlates 0.11 at 1 s and 0.98 at 30 s. The order-event layer is usable at 5 s and coarser; fine 1 s trade flow is not.
- **Later validator, 23 and 28 April (`armored_v5/reports/`).** On 28 April: median mid difference 0 ticks (pass), p95 9 ticks (fail against 1 tick), trade-count correlation 0.80 (fail against 0.90), volume correlation 0.82 (fail against 0.95), and the broker feed's receive lag a median of 1.6 s on that machine (fail). The calibrator later treated most of the raw lag as host clock skew and centred it.
- **Coverage.** Only 10 to 11 paired sessions of good quality were captured, against 20 planned, with no options-expiry or quarter-end days.
- The strategies these feeds were meant to support did not turn out to have an edge. This repository is measurement tooling. Its main result is a negative one: at 1 s resolution the two feeds do not give the same features.

## Repository layout

```
rithmicizer/src/canonical/   book builders, canonical schema, streaming decoder
rithmicizer/src/compare/     parity audits
rithmicizer/src/...          aggregation modes, feature runner, multi-day pipeline, IO
rithmicizer/scripts/         numbered runners 01-27
rithmicizer/tests/           pytest suite (synthetic fixtures)
rithmicizer/config/          sessions, modes, feature set, example multi-day manifest
rithmicizer/reports/         order-event parity summary
feed_audit/                  first one-day book and transport audit, with summaries
armored_v5/v5/feed/          typed feed layer: adapters, validator, degradation, calibrator, perturbation
armored_v5/tests/            unit tests (synthetic) and integration tests (skip without data)
armored_v5/reports/          two daily parity reports
```

## How to run

- Python 3.11, `pip install -r requirements.txt`.
- `cd rithmicizer && python -m pytest tests -q` and `cd armored_v5 && python -m pytest`. The unit tests use synthetic events. Integration tests and the streaming end-to-end test skip when data or protobuf stubs are missing.
- Data is not included. Databento MBO data must be obtained from Databento under its licence. Broker capture files come from your own broker session.
- The broker's protobuf definitions and generated stubs belong to the broker's SDK, which may not be redistributed, so they are not included. The code that parses broker messages (`rithmic_dbo_streaming.py`, `rithmic_proto_audit.py`, `armored_v5/v5/feed/rithmic_parser/`) needs them; point `RITHMIC_PROTO_DIR` (generated stubs) or `RITHMIC_PROTO_SRC_DIR` (`.proto` sources) at your own copy. The book builders, schema and audits on already-decoded frames do not need them.

## Limitations

- One instrument (NQ) and a few weeks of paired captures; the first audit covers one day.
- Book validity after warmup on the broker feed was not solved, so depth-based features were never shown to transport between feeds.
- Some docstrings refer to a build plan and to internal step numbers that are not included.
- The paper-trading runner and strategy code that consumed these features are left out.
