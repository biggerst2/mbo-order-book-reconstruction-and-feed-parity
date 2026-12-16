"""Per-symbol tick-size registry.

Databento and Rithmic both report prices in their own native units. To convert
to the canonical ``price_ticks`` integer, we need to know the minimum price
increment per product. This registry is the single source of truth.

USD prices in Databento DBN are stored as int64 scaled by 1e9
(``FIXED_PRICE_SCALE``). To convert to canonical ticks::

    price_ticks = databento_int64_price // tick_size_scaled

where ``tick_size_scaled = tick_size_usd * 1_000_000_000``.

Symbol roots are matched case-sensitively against the canonical symbol after
stripping any contract-month suffix (``NQM6`` → ``NQ``, ``ESH6`` → ``ES``).
"""

from __future__ import annotations

from typing import Final

# Databento fixed-point scale: 1 USD == 1_000_000_000 raw price units.
FIXED_PRICE_SCALE: Final[int] = 1_000_000_000

# Minimum-price-increment per product root, in USD.
# Source: CME contract specs as of 2026-05; verify whenever a new symbol is added.
_TICK_SIZES_USD: Final[dict[str, float]] = {
    "NQ":  0.25,    # E-mini Nasdaq-100
    "MNQ": 0.25,    # Micro E-mini Nasdaq-100
    "ES":  0.25,    # E-mini S&P 500
    "MES": 0.25,    # Micro E-mini S&P 500
    "RTY": 0.10,    # E-mini Russell 2000
    "M2K": 0.10,    # Micro E-mini Russell 2000
    "YM":  1.0,     # E-mini Dow
    "MYM": 1.0,     # Micro E-mini Dow
    "6E":  0.00005, # Euro FX (1 tick = $6.25 / contract = 0.00005 EUR/USD)
    "M6E": 0.0001,  # Micro Euro FX
    "ZN":  0.015625,  # 10-Year T-Note (1/64 USD)
    "ZB":  0.03125,   # 30-Year T-Bond (1/32 USD)
    "ZF":  0.0078125, # 5-Year T-Note (1/128 USD)
    "GC":  0.10,    # Gold
    "MGC": 0.10,    # Micro Gold
    "CL":  0.01,    # Crude Oil
    "MCL": 0.01,    # Micro Crude
}

# Pre-computed scaled tick sizes for fast lookup.
_TICK_SIZES_SCALED: Final[dict[str, int]] = {
    root: round(usd * FIXED_PRICE_SCALE)
    for root, usd in _TICK_SIZES_USD.items()
}


def normalize_symbol_root(symbol: str) -> str:
    """Strip contract-month suffix from a symbol.

    Examples::

        NQM6  -> NQ
        NQ.FUT -> NQ
        NQ.c.0 -> NQ
        ESH26 -> ES
        6EM6  -> 6E

    Conservative: scan from the right, stripping digits + 1 month letter +
    optional decade digit. Special-case ``.FUT`` / ``.c.N`` Databento suffixes.
    """
    if "." in symbol:
        symbol = symbol.split(".", 1)[0]
    # Strip trailing contract month suffix: optional decade digit + month letter + year digit
    # e.g. "NQM6", "NQM26", "ESH6", "6EM6"
    # We walk back from the end while we still match the pattern.
    if not symbol:
        return symbol
    # Common futures month codes: F G H J K M N Q U V X Z
    months = set("FGHJKMNQUVXZ")
    suffix_len = 0
    s = symbol
    # Trailing digits.
    while suffix_len < len(s) and s[len(s) - 1 - suffix_len].isdigit():
        suffix_len += 1
    if 1 <= suffix_len <= 2 and len(s) - suffix_len >= 1 and s[len(s) - suffix_len - 1] in months:
        # Strip one month letter too.
        return s[: len(s) - suffix_len - 1]
    return s


def tick_size_usd(symbol: str) -> float:
    """USD tick size for the given symbol (raw or contract-coded)."""
    root = normalize_symbol_root(symbol)
    try:
        return _TICK_SIZES_USD[root]
    except KeyError as exc:
        raise KeyError(
            f"Unknown tick size for symbol {symbol!r} (root={root!r}). "
            f"Add to v5/feed/tick_sizes.py."
        ) from exc


def tick_size_scaled(symbol: str) -> int:
    """Scaled (price-units) tick size — divide a Databento int64 price by this."""
    root = normalize_symbol_root(symbol)
    try:
        return _TICK_SIZES_SCALED[root]
    except KeyError as exc:
        raise KeyError(
            f"Unknown tick size for symbol {symbol!r} (root={root!r}). "
            f"Add to v5/feed/tick_sizes.py."
        ) from exc


__all__ = [
    "FIXED_PRICE_SCALE",
    "normalize_symbol_root",
    "tick_size_scaled",
    "tick_size_usd",
]
