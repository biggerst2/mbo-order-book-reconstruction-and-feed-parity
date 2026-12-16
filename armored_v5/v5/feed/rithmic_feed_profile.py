"""Rithmic feed profile: measured properties of the live Rithmic stream.

Reference: the V5 build plan (not included) §1.7.4.

The profile captures the structural and timing differences between Rithmic
and Databento as observed on paired captures. The ``rithmic_degradation``
transform (§1.7.4 step 10) uses this profile to make historical Databento
look statistically equivalent to live Rithmic.

Each field is an EMPIRICAL distribution / rate measured from data, not a
guess. The calibrator (``calibrate_from_paired_captures``) takes a directory
of paired-capture days and persists a fitted profile to YAML.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EmpiricalDistribution:
    """Quantile-based empirical distribution.

    Stored as a list of (cumulative_prob, value) pairs. Sampling is done by
    inverse-CDF interpolation in the degradation transform.
    """
    samples_n: int
    quantiles: tuple[tuple[float, float], ...]  # (cdf, value) pairs, monotone
    unit: str                                   # "ns" / "ticks" / "fraction"

    def median(self) -> float:
        # Find the quantile straddling 0.5; linearly interpolate.
        for i in range(len(self.quantiles) - 1):
            q0, v0 = self.quantiles[i]
            q1, v1 = self.quantiles[i + 1]
            if q0 <= 0.5 <= q1:
                if q1 == q0:
                    return float(v0)
                t = (0.5 - q0) / (q1 - q0)
                return float(v0 + t * (v1 - v0))
        if self.quantiles:
            return float(self.quantiles[-1][1])
        return 0.0


# Plan §1.7.4 default profile fields. Each must be re-fitted from paired
# captures before use.
@dataclass(frozen=True)
class RithmicFeedProfile:
    """Statistical profile of the Rithmic feed for degradation calibration."""
    symbol: str                                # e.g. "NQM6"
    captures_used: tuple[str, ...]             # paired-day labels used to fit
    timestamp_jitter_distribution: EmpiricalDistribution     # ts_recv - ts_event (ns)
    trade_coalescing_probability: float        # 0..1
    trade_coalescing_window_ns: int            # window within which to coalesce
    order_id_dropout_rate: float               # 0..1
    sequence_gap_rate_per_session: float       # gaps per RTH session
    bbo_message_delay_distribution: EmpiricalDistribution    # Rith BBO emit lag (ns)
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Tuples -> lists for YAML readability.
        d["captures_used"] = list(self.captures_used)
        d["notes"] = list(self.notes)
        d["timestamp_jitter_distribution"]["quantiles"] = [
            list(q) for q in self.timestamp_jitter_distribution.quantiles
        ]
        d["bbo_message_delay_distribution"]["quantiles"] = [
            list(q) for q in self.bbo_message_delay_distribution.quantiles
        ]
        return d

    def to_yaml_text(self) -> str:
        """Format profile as YAML-compatible JSON (PyYAML-free dependency)."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _build_empirical(samples: list[float], unit: str,
                      quantile_count: int = 21) -> EmpiricalDistribution:
    """Build an empirical distribution from a list of samples.

    Stores quantiles at ``quantile_count`` evenly-spaced points (default 21
    -> every 5% step). Inverse-CDF interpolation in the degradation step.
    """
    if not samples:
        return EmpiricalDistribution(samples_n=0, quantiles=(), unit=unit)
    sorted_s = sorted(samples)
    pts: list[tuple[float, float]] = []
    for i in range(quantile_count):
        cdf = i / (quantile_count - 1)
        idx = int(round(cdf * (len(sorted_s) - 1)))
        pts.append((cdf, float(sorted_s[idx])))
    return EmpiricalDistribution(
        samples_n=len(samples),
        quantiles=tuple(pts),
        unit=unit,
    )


__all__ = [
    "EmpiricalDistribution",
    "RithmicFeedProfile",
    "_build_empirical",
]
