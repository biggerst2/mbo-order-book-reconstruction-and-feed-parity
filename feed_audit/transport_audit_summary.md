# Transport audit -- NQ 2026-04-15 RTH

Runtime: 184.6s

## Test 1 -- per-level PRICE exact match (+/-1ms)

| Level | n | price match % |
|---|---|---|
| bb[0] | 432,914 | 10.67% |
| bb[1] | 432,914 | 10.68% |
| bb[2] | 432,914 | 10.68% |
| bb[3] | 432,914 | 10.69% |
| bb[4] | 432,914 | 10.68% |
| ba[0] | 432,914 | 10.59% |
| ba[1] | 432,914 | 10.59% |
| ba[2] | 432,914 | 10.60% |
| ba[3] | 432,914 | 10.60% |
| ba[4] | 432,914 | 10.59% |

## Test 2 -- per-level SIZE match (+/-10%)

| Level | n | size-within-10% % |
|---|---|---|
| bb[0] | 432,914 | 21.72% |
| bb[1] | 432,914 | 20.52% |
| bb[2] | 432,914 | 22.59% |
| bb[3] | 432,914 | 22.44% |
| bb[4] | 432,914 | 23.08% |
| ba[0] | 432,914 | 21.36% |
| ba[1] | 432,914 | 20.38% |
| ba[2] | 432,914 | 22.90% |
| ba[3] | 432,914 | 22.75% |
| ba[4] | 432,914 | 22.61% |

## Test 3 -- aggregate depth (sum L1-L5 per side)

| Side | Pearson | MAE | mean DB | mean Rith | % within 10% |
|---|---|---|---|---|---|
| bid | 0.666 | 4.53 | 26.2 | 26.1 | 40.33% |
| ask | 0.587 | 4.86 | 26.5 | 26.5 | 40.57% |

## Tests 4 & 5 -- feature-level transport (primary table, 1-s bars)

| feature | cross-feed Pearson | IC_DB 300s | IC_R 300s | IC_DB 600s | IC_R 600s | 300s | 600s | OVERALL |
|---|---|---|---|---|---|---|---|---|
| ofi_200 | -0.017 | -0.0023 | 0.0014 | -0.0060 | 0.0009 | FAIL | FAIL | **FAIL** |
| ofi_500 | -0.051 | -0.0014 | 0.0033 | -0.0011 | 0.0038 | FAIL | FAIL | **FAIL** |
| ofi_1000 | 0.108 | -0.0011 | 0.0035 | -0.0031 | 0.0029 | FAIL | FAIL | **FAIL** |
| ofi_5000 | 0.646 | -0.0119 | 0.0022 | -0.0155 | 0.0007 | GRAY | GRAY | **GRAY** |
| cancel_L1 | 0.455 | 0.0514 | 0.0462 | 0.1011 | 0.0932 | FAIL | FAIL | **FAIL** |
| cancel_L2_5 | 0.487 | 0.0674 | 0.0624 | 0.1206 | 0.1100 | FAIL | FAIL | **FAIL** |
| depth_imb | 0.312 | -0.0561 | -0.0479 | -0.0363 | -0.0271 | FAIL | FAIL | **FAIL** |

## Secondary: cross-feed Pearson under smoothing

The pre-registered gate (Pearson >= 0.7 at 1-s bars) was applied above.
This table shows how the feature correlation improves when features are
smoothed (rolling mean) before correlation. This reveals whether the
divergence is microstructure jitter (high-freq noise that averages out)
or a true structural disagreement.

| feature | 1-s | 5-s | 10-s | 30-s |
|---|---|---|---|---|
| ofi_200 | -0.017 | 0.093 | 0.105 | 0.083 |
| ofi_500 | -0.051 | 0.253 | 0.273 | 0.251 |
| ofi_1000 | 0.108 | 0.645 | 0.734 | 0.756 |
| ofi_5000 | 0.646 | 0.788 | 0.839 | 0.841 |
| cancel_L1 | 0.455 | 0.756 | 0.831 | 0.912 |
| cancel_L2_5 | 0.487 | 0.781 | 0.841 | 0.904 |
| depth_imb | 0.312 | 0.661 | 0.756 | 0.856 |

## Secondary: IC-preservation independent of Pearson gate

Pre-registered verdict above requires BOTH Pearson >=0.7 AND IC preservation
within 30%. If we drop the Pearson gate and ask only 'does the feature
predict similarly on the two feeds', we get the following (same sign AND
|IC_r - IC_db|/|IC_db| <= 0.30):

| feature | horizon | IC_DB | IC_R | same sign | |delta|/|IC_db| | IC preserved? |
|---|---|---|---|---|---|---|
| ofi_200 | 300s | -0.0023 | +0.0014 | no | 1.59 | no |
| ofi_200 | 600s | -0.0060 | +0.0009 | no | 1.15 | no |
| ofi_500 | 300s | -0.0014 | +0.0033 | no | 3.41 | no |
| ofi_500 | 600s | -0.0011 | +0.0038 | no | 4.59 | no |
| ofi_1000 | 300s | -0.0011 | +0.0035 | no | 4.24 | no |
| ofi_1000 | 600s | -0.0031 | +0.0029 | no | 1.95 | no |
| ofi_5000 | 300s | -0.0119 | +0.0022 | no | 1.19 | no |
| ofi_5000 | 600s | -0.0155 | +0.0007 | no | 1.05 | no |
| cancel_L1 | 300s | +0.0514 | +0.0462 | yes | 0.10 | yes |
| cancel_L1 | 600s | +0.1011 | +0.0932 | yes | 0.08 | yes |
| cancel_L2_5 | 300s | +0.0674 | +0.0624 | yes | 0.08 | yes |
| cancel_L2_5 | 600s | +0.1206 | +0.1100 | yes | 0.09 | yes |
| depth_imb | 300s | -0.0561 | -0.0479 | yes | 0.15 | yes |
| depth_imb | 600s | -0.0363 | -0.0271 | yes | 0.25 | yes |

## Verdict counts
- PASS: 0
- GRAY: 1
- FAIL: 6

## Decision
**BUY_MBO_SUBSCRIPTION_SKIP_DA**

0-1 features transport cleanly. Buy the Databento MBO Live subscription. Domain adaptation from historical DB to live Rithmic is not feasible on this evidence.