# Feed Parity Report — NQM6 2026-04-23

Coverage tag: `v1.5-relaxed`
Bin size: 1s

## 1. BBO parity (mid + spread)
_no aligned bins; both feeds need BBO events_

## 2. Trade-count parity (1s bins)
## 3. Volume parity (1s bins)
- Bins: 23400
- Trade-count Pearson r: **nan**
- Volume Pearson r:      **nan**

## 4. Timestamp lag (ts_recv - ts_event)
- Rithmic: _no events_
- Databento: _no events_

## §1.7.9 acceptance gates
- [FAIL] trade_count_corr >= 0.90 (got nan)
- [FAIL] trade_volume_corr >= 0.95 (got nan)

## 5-10. Deferred sections (Phase 3+)

These sections require trained features and a fitted ensemble:

- Section 5 — feature correlation per feed_class (requires §1.7.6)
- Section 6 — feature IC sign stability across CPCV folds
- Section 7 — model signal correlation (requires Phase 4 cohort)
- Section 8 — action parity (requires Phase 5 aggregator)
- Section 9 — paper PnL parity (requires Phase 5 sizer + simulator)
- Section 10 — quarantined features list (output of §1.7.11)
