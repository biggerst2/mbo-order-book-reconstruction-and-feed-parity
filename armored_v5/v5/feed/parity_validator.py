"""Feed parity validator (plan §1.7.8).

Compares two CanonicalMarketEvent streams covering the same wall-clock window
on the same symbol — one from Databento (after rithmic_degradation), one from
Rithmic — and computes the parity metrics required by §1.7.8 sections 1-4:

  1. BBO parity     — median and p95 of (mid_databento - mid_rithmic) per ms.
  2. Trade count parity — correlation of trade counts in 1s bins.
  3. Volume parity      — correlation of volume in 1s bins.
  4. Timestamp lag      — distribution of (ts_recv - ts_event) per feed.

Sections 5-10 (feature corr, IC stability, model signal corr, action parity,
PnL parity, quarantined-features list) require trained features and a fitted
ensemble; they are emitted as stubs by the report generator until Phase 3+.

The validator is stream-friendly: it walks events in chronological order and
maintains O(N_bins) memory rather than O(N_events).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from v5.feed.canonical_schema import CanonicalMarketEvent

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class LatencyStats:
    """ts_recv - ts_event statistics for one feed."""
    n: int
    median_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    mean_ms: float


@dataclass(frozen=True)
class BboParityStats:
    """Mid-price differential statistics (databento - rithmic)."""
    n_aligned_bins: int
    median_diff_ticks: float
    p95_abs_diff_ticks: float
    p99_abs_diff_ticks: float
    spread_diff_median_ticks: float
    spread_diff_p95_ticks: float


@dataclass(frozen=True)
class CountParityStats:
    """Trade-count / volume Pearson correlation in 1s bins."""
    n_bins: int
    trade_count_corr: float
    volume_corr: float


@dataclass
class ParityReport:
    """Computed parity metrics for one paired day / symbol.

    Plan §1.7.9 acceptance thresholds (locked):
      - mid_price_diff: median <= 0.25 ticks, p95 <= 1.00 tick
      - quoted_spread_diff: median <= 0.50 ticks, p95 <= 2.00 ticks
      - 1s trade_volume_corr >= 0.95
      - 1s trade_count_corr  >= 0.90
      - timestamp_lag: median <= 100ms, p95 <= 300ms
    """
    symbol: str
    date: str                              # YYYY-MM-DD
    coverage_tag: str = "v1.5-relaxed"     # see CHANGELOG.md 2026-05-22
    bin_size_seconds: int = 1
    rithmic_latency: LatencyStats | None = None
    databento_latency: LatencyStats | None = None
    bbo_parity: BboParityStats | None = None
    count_parity: CountParityStats | None = None
    # Sections 5-10 stubs.
    feature_correlation: dict[str, float] | None = None
    feature_ic_sign_stability: dict[str, int] | None = None
    model_signal_correlation: float | None = None
    action_parity_pct: float | None = None
    paper_pnl_parity: dict[str, float] | None = None
    quarantined_features: list[str] = field(default_factory=list)

    def acceptance_summary(self) -> dict[str, tuple[bool, str]]:
        """Apply §1.7.9 thresholds. Returns {gate_name: (passed, detail)}."""
        out: dict[str, tuple[bool, str]] = {}
        if self.bbo_parity is not None:
            b = self.bbo_parity
            out["mid_price_median <= 0.25 ticks"] = (
                abs(b.median_diff_ticks) <= 0.25,
                f"got {b.median_diff_ticks:+.4f}",
            )
            out["mid_price_p95 <= 1.00 tick"] = (
                b.p95_abs_diff_ticks <= 1.00,
                f"got {b.p95_abs_diff_ticks:.4f}",
            )
            out["spread_diff_median <= 0.50 ticks"] = (
                abs(b.spread_diff_median_ticks) <= 0.50,
                f"got {b.spread_diff_median_ticks:+.4f}",
            )
            out["spread_diff_p95 <= 2.00 ticks"] = (
                b.spread_diff_p95_ticks <= 2.00,
                f"got {b.spread_diff_p95_ticks:.4f}",
            )
        if self.count_parity is not None:
            c = self.count_parity
            out["trade_count_corr >= 0.90"] = (
                c.trade_count_corr >= 0.90,
                f"got {c.trade_count_corr:.4f}",
            )
            out["trade_volume_corr >= 0.95"] = (
                c.volume_corr >= 0.95,
                f"got {c.volume_corr:.4f}",
            )
        for label, latency in (
            ("rithmic", self.rithmic_latency),
            ("databento", self.databento_latency),
        ):
            if latency is not None:
                out[f"{label} ts_lag median <= 100ms"] = (
                    latency.median_ms <= 100.0,
                    f"got {latency.median_ms:.2f} ms",
                )
                out[f"{label} ts_lag p95 <= 300ms"] = (
                    latency.p95_ms <= 300.0,
                    f"got {latency.p95_ms:.2f} ms",
                )
        return out

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2, default=str)


# ----------------------- pure-Python percentile helpers -----------------------
# numpy is available but we keep these dependency-free for the validator core
# (numpy is only required by the runner script for large datasets).

def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    sorted_v = sorted(values)
    if len(sorted_v) == 1:
        return float(sorted_v[0])
    k = (len(sorted_v) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_v) - 1)
    if f == c:
        return float(sorted_v[f])
    return float(sorted_v[f] + (sorted_v[c] - sorted_v[f]) * (k - f))


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = 0.0
    sx = 0.0
    sy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        sx += dx * dx
        sy += dy * dy
    denom = (sx * sy) ** 0.5
    if denom == 0.0:
        return float("nan")
    return float(num / denom)


# ----------------------------- per-feed accumulator ----------------------------

@dataclass
class _FeedBucket:
    """Per-second bucket for one feed."""
    last_bid_ticks: int | None = None
    last_ask_ticks: int | None = None
    last_mid_ticks_x2: int | None = None  # bid+ask (avoid float drift on /2)
    last_spread_ticks: int | None = None
    trade_count: int = 0
    volume: int = 0


def _make_buckets(start_ns: int, end_ns: int, bin_size_seconds: int) -> dict[int, _FeedBucket]:
    """Pre-allocate empty buckets for the wall-clock window.

    Bin index = (ts_event_ns // (bin_size_seconds * NS_PER_SECOND)).
    """
    step_ns = bin_size_seconds * NS_PER_SECOND
    start_bin = start_ns // step_ns
    end_bin = (end_ns + step_ns - 1) // step_ns
    return {b: _FeedBucket() for b in range(start_bin, end_bin)}


def _process_event_into_bucket(
    bucket: _FeedBucket,
    prev_bucket: _FeedBucket | None,
    event: CanonicalMarketEvent,
) -> None:
    """Update bucket state with one event.

    For BBO events: update last_bid_ticks / last_ask_ticks / mid / spread.
    For TRADE events: accumulate trade_count and volume.
    Other event types do not contribute to parity sections 1-4.
    """
    if event.event_type == "BBO":
        if event.side == "BID":
            bucket.last_bid_ticks = event.price_ticks
        elif event.side == "ASK":
            bucket.last_ask_ticks = event.price_ticks
        # Carry the other side forward from the previous bucket if needed.
        if bucket.last_bid_ticks is None and prev_bucket is not None:
            bucket.last_bid_ticks = prev_bucket.last_bid_ticks
        if bucket.last_ask_ticks is None and prev_bucket is not None:
            bucket.last_ask_ticks = prev_bucket.last_ask_ticks
        if bucket.last_bid_ticks is not None and bucket.last_ask_ticks is not None:
            bucket.last_mid_ticks_x2 = bucket.last_bid_ticks + bucket.last_ask_ticks
            bucket.last_spread_ticks = bucket.last_ask_ticks - bucket.last_bid_ticks
    elif event.event_type == "TRADE":
        bucket.trade_count += 1
        bucket.volume += event.size_contracts


# ----------------------------- main entry point -------------------------------

def compute_parity_report(
    rithmic_events: Iterable[CanonicalMarketEvent],
    databento_events: Iterable[CanonicalMarketEvent],
    symbol: str,
    date_str: str,
    start_ns: int,
    end_ns: int,
    bin_size_seconds: int = 1,
    coverage_tag: str = "v1.5-relaxed",
) -> ParityReport:
    """Compute parity sections 1-4 from two paired event streams.

    Args:
      rithmic_events / databento_events: chronologically-ordered canonical
        event iterators. Both must cover the same [start_ns, end_ns] window.
      symbol: e.g. "NQM6".
      date_str: e.g. "2026-04-23".
      start_ns / end_ns: window edges; events outside are ignored.
      bin_size_seconds: aggregation granularity for §1.7.8 §2-3 (default 1s).
      coverage_tag: stamped on the report to flag dataset representativeness
        (see CHANGELOG.md 2026-05-22).

    Returns:
      ParityReport. Call ``acceptance_summary()`` for §1.7.9 gate evaluation.
    """
    step_ns = bin_size_seconds * NS_PER_SECOND
    rith_buckets = _make_buckets(start_ns, end_ns, bin_size_seconds)
    db_buckets = _make_buckets(start_ns, end_ns, bin_size_seconds)
    rith_lat: list[float] = []
    db_lat: list[float] = []

    def _consume(
        events: Iterable[CanonicalMarketEvent],
        buckets: dict[int, _FeedBucket],
        latencies: list[float],
    ) -> None:
        prev_b: _FeedBucket | None = None
        for ev in events:
            if ev.ts_event_ns < start_ns or ev.ts_event_ns >= end_ns:
                continue
            latencies.append((ev.ts_recv_ns - ev.ts_event_ns) / NS_PER_MS)
            b_idx = ev.ts_event_ns // step_ns
            bucket = buckets.get(b_idx)
            if bucket is None:
                continue
            _process_event_into_bucket(bucket, prev_b, ev)
            prev_b = bucket

    _consume(rithmic_events, rith_buckets, rith_lat)
    _consume(databento_events, db_buckets, db_lat)

    # Carry mid/spread state forward through empty bins (BBO is a step function).
    def _carry_forward(buckets: dict[int, _FeedBucket]) -> None:
        prev: _FeedBucket | None = None
        for idx in sorted(buckets):
            b = buckets[idx]
            if b.last_bid_ticks is None and prev is not None:
                b.last_bid_ticks = prev.last_bid_ticks
            if b.last_ask_ticks is None and prev is not None:
                b.last_ask_ticks = prev.last_ask_ticks
            if (b.last_mid_ticks_x2 is None
                    and b.last_bid_ticks is not None
                    and b.last_ask_ticks is not None):
                b.last_mid_ticks_x2 = b.last_bid_ticks + b.last_ask_ticks
                b.last_spread_ticks = b.last_ask_ticks - b.last_bid_ticks
            prev = b

    _carry_forward(rith_buckets)
    _carry_forward(db_buckets)

    # ---- Section 1: BBO parity (mid + spread diff distributions) ----
    mid_diffs_ticks: list[float] = []
    spread_diffs_ticks: list[float] = []
    for idx in sorted(rith_buckets):
        r = rith_buckets[idx]
        d = db_buckets.get(idx)
        if d is None:
            continue
        if r.last_mid_ticks_x2 is None or d.last_mid_ticks_x2 is None:
            continue
        # /2 stays integer-safe here because we measure DIFFs and a half-tick
        # offset cancels out across feeds.
        mid_diffs_ticks.append((d.last_mid_ticks_x2 - r.last_mid_ticks_x2) / 2.0)
        if r.last_spread_ticks is not None and d.last_spread_ticks is not None:
            spread_diffs_ticks.append(float(d.last_spread_ticks - r.last_spread_ticks))

    bbo = None
    if mid_diffs_ticks:
        bbo = BboParityStats(
            n_aligned_bins=len(mid_diffs_ticks),
            median_diff_ticks=float(median(mid_diffs_ticks)),
            p95_abs_diff_ticks=_percentile([abs(x) for x in mid_diffs_ticks], 95.0),
            p99_abs_diff_ticks=_percentile([abs(x) for x in mid_diffs_ticks], 99.0),
            spread_diff_median_ticks=float(median(spread_diffs_ticks)) if spread_diffs_ticks else float("nan"),
            spread_diff_p95_ticks=_percentile([abs(x) for x in spread_diffs_ticks], 95.0) if spread_diffs_ticks else float("nan"),
        )

    # ---- Sections 2-3: trade count + volume correlation ----
    trade_counts_r: list[float] = []
    trade_counts_d: list[float] = []
    volumes_r: list[float] = []
    volumes_d: list[float] = []
    for idx in sorted(rith_buckets):
        r = rith_buckets[idx]
        d = db_buckets.get(idx)
        if d is None:
            continue
        trade_counts_r.append(float(r.trade_count))
        trade_counts_d.append(float(d.trade_count))
        volumes_r.append(float(r.volume))
        volumes_d.append(float(d.volume))
    count_par = None
    if trade_counts_r:
        count_par = CountParityStats(
            n_bins=len(trade_counts_r),
            trade_count_corr=_pearson(trade_counts_r, trade_counts_d),
            volume_corr=_pearson(volumes_r, volumes_d),
        )

    # ---- Section 4: timestamp lag ----
    def _latency_stats(samples: list[float]) -> LatencyStats | None:
        if not samples:
            return None
        return LatencyStats(
            n=len(samples),
            median_ms=float(median(samples)),
            p95_ms=_percentile(samples, 95.0),
            p99_ms=_percentile(samples, 99.0),
            min_ms=float(min(samples)),
            max_ms=float(max(samples)),
            mean_ms=float(sum(samples) / len(samples)),
        )

    return ParityReport(
        symbol=symbol,
        date=date_str,
        coverage_tag=coverage_tag,
        bin_size_seconds=bin_size_seconds,
        rithmic_latency=_latency_stats(rith_lat),
        databento_latency=_latency_stats(db_lat),
        bbo_parity=bbo,
        count_parity=count_par,
    )


# ----------------------------- markdown rendering -----------------------------

def render_markdown(report: ParityReport) -> str:
    """Render a §1.7.8 markdown parity report.

    Sections 1-4 are populated from the report. Sections 5-10 are explicitly
    labelled as deferred until Phase 3+ (require trained features / models).
    """
    lines: list[str] = []
    L = lines.append
    L(f"# Feed Parity Report — {report.symbol} {report.date}")
    L("")
    L(f"Coverage tag: `{report.coverage_tag}`")
    L(f"Bin size: {report.bin_size_seconds}s")
    L("")
    L("## 1. BBO parity (mid + spread)")
    if report.bbo_parity is None:
        L("_no aligned bins; both feeds need BBO events_")
    else:
        b = report.bbo_parity
        L(f"- Aligned 1s bins: {b.n_aligned_bins}")
        L(f"- Median mid diff (DB - Rith): **{b.median_diff_ticks:+.4f}** ticks")
        L(f"- |mid diff| p95: **{b.p95_abs_diff_ticks:.4f}** ticks")
        L(f"- |mid diff| p99: {b.p99_abs_diff_ticks:.4f} ticks")
        L(f"- Spread diff median: {b.spread_diff_median_ticks:+.4f} ticks")
        L(f"- |spread diff| p95:  {b.spread_diff_p95_ticks:.4f} ticks")
    L("")
    L("## 2. Trade-count parity (1s bins)")
    L("## 3. Volume parity (1s bins)")
    if report.count_parity is None:
        L("_no trade events on at least one feed_")
    else:
        c = report.count_parity
        L(f"- Bins: {c.n_bins}")
        L(f"- Trade-count Pearson r: **{c.trade_count_corr:.4f}**")
        L(f"- Volume Pearson r:      **{c.volume_corr:.4f}**")
    L("")
    L("## 4. Timestamp lag (ts_recv - ts_event)")
    for label, lat in (("Rithmic", report.rithmic_latency), ("Databento", report.databento_latency)):
        if lat is None:
            L(f"- {label}: _no events_")
        else:
            L(f"- {label}: n={lat.n}, median {lat.median_ms:.2f} ms, "
              f"p95 {lat.p95_ms:.2f} ms, p99 {lat.p99_ms:.2f} ms, max {lat.max_ms:.2f} ms")
    L("")
    L("## §1.7.9 acceptance gates")
    summary = report.acceptance_summary()
    if not summary:
        L("_insufficient data to evaluate_")
    else:
        for gate, (passed, detail) in summary.items():
            mark = "OK  " if passed else "FAIL"
            L(f"- [{mark}] {gate} ({detail})")
    L("")
    L("## 5-10. Deferred sections (Phase 3+)")
    L("")
    L("These sections require trained features and a fitted ensemble:")
    L("")
    L("- Section 5 — feature correlation per feed_class (requires §1.7.6)")
    L("- Section 6 — feature IC sign stability across CPCV folds")
    L("- Section 7 — model signal correlation (requires Phase 4 cohort)")
    L("- Section 8 — action parity (requires Phase 5 aggregator)")
    L("- Section 9 — paper PnL parity (requires Phase 5 sizer + simulator)")
    L("- Section 10 — quarantined features list (output of §1.7.11)")
    return "\n".join(lines) + "\n"


def write_report(report: ParityReport, out_dir: Path) -> tuple[Path, Path]:
    """Persist a parity report to disk as both JSON and markdown.

    Returns (json_path, md_path).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_symbol = report.symbol.replace("/", "_")
    base = out_dir / f"feed_parity_{safe_symbol}_{report.date}"
    json_path = base.with_suffix(".json")
    md_path = base.with_suffix(".md")
    json_path.write_text(report.to_json())
    md_path.write_text(render_markdown(report))
    return json_path, md_path


__all__ = [
    "BboParityStats",
    "CountParityStats",
    "LatencyStats",
    "ParityReport",
    "compute_parity_report",
    "render_markdown",
    "write_report",
]
