# Feed Parity Report — NQM6 2026-04-28

Coverage tag: `v1.5-relaxed`
Bin size: 1s

## 1. BBO parity (mid + spread)
- Aligned 1s bins: 23400
- Median mid diff (DB - Rith): **+0.0000** ticks
- |mid diff| p95: **9.0000** ticks
- |mid diff| p99: 73.0050 ticks
- Spread diff median: +0.0000 ticks
- |spread diff| p95:  0.0000 ticks

## 2. Trade-count parity (1s bins)
## 3. Volume parity (1s bins)
- Bins: 23400
- Trade-count Pearson r: **0.8011**
- Volume Pearson r:      **0.8190**

## 4. Timestamp lag (ts_recv - ts_event)
- Rithmic: n=23663900, median 1598.55 ms, p95 17018.38 ms, p99 25979.04 ms, max 107101.58 ms
- Databento: n=19536269, median 0.10 ms, p95 0.70 ms, p99 2.23 ms, max 79.79 ms

## §1.7.9 acceptance gates
- [OK  ] mid_price_median <= 0.25 ticks (got +0.0000)
- [FAIL] mid_price_p95 <= 1.00 tick (got 9.0000)
- [OK  ] spread_diff_median <= 0.50 ticks (got +0.0000)
- [OK  ] spread_diff_p95 <= 2.00 ticks (got 0.0000)
- [FAIL] trade_count_corr >= 0.90 (got 0.8011)
- [FAIL] trade_volume_corr >= 0.95 (got 0.8190)
- [FAIL] rithmic ts_lag median <= 100ms (got 1598.55 ms)
- [FAIL] rithmic ts_lag p95 <= 300ms (got 17018.38 ms)
- [OK  ] databento ts_lag median <= 100ms (got 0.10 ms)
- [OK  ] databento ts_lag p95 <= 300ms (got 0.70 ms)

## 5-10. Deferred sections (Phase 3+)

These sections require trained features and a fitted ensemble:

- Section 5 — feature correlation per feed_class (requires §1.7.6)
- Section 6 — feature IC sign stability across CPCV folds
- Section 7 — model signal correlation (requires Phase 4 cohort)
- Section 8 — action parity (requires Phase 5 aggregator)
- Section 9 — paper PnL parity (requires Phase 5 sizer + simulator)
- Section 10 — quarantined features list (output of §1.7.11)
