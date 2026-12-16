"""Order-book state machine shared by the canonical v4 builders.

Separated from the vendor adapters so the book logic can be tested
independently and reused by the Rithmic adapter once that lands.

The state machine tracks per-order records (``orders``) and per-level
aggregate volumes (``bid_levels``/``ask_levels``). ``book_valid`` starts
``True`` and flips to ``False`` as soon as we see anything that makes the
book untrustworthy — empty side, crossed book, or an explicit
``F_MAYBE_BAD_BOOK`` flag — and only resets when ``reset()`` is called
(e.g. on a Databento ``R`` record).
"""

from __future__ import annotations

from sortedcontainers import SortedDict


class OrderBookState:
    """Price-level order book driven by MBO add/cancel/modify/fill deltas."""

    def __init__(self) -> None:
        # Bid side keyed by negative price so the first item is best.
        self._bids: SortedDict = SortedDict()
        # Ask side keyed by price.
        self._asks: SortedDict = SortedDict()
        # order_id -> (side "B"/"A", price, size)
        self._orders: dict[int, tuple[str, float, float]] = {}
        self.book_valid: bool = True
        self.invalid_reason: str = ""

    # ---- public read API ------------------------------------------------

    def best_bid(self) -> float:
        if not self._bids:
            return 0.0
        neg_price, _ = self._bids.peekitem(0)
        return -float(neg_price)

    def best_ask(self) -> float:
        if not self._asks:
            return 0.0
        price, _ = self._asks.peekitem(0)
        return float(price)

    def has_order(self, order_id: int) -> bool:
        return order_id in self._orders

    def get_order(self, order_id: int) -> tuple[str, float, float] | None:
        return self._orders.get(order_id)

    # ---- mutations ------------------------------------------------------

    def reset(self) -> None:
        """Clear the whole book. Databento R records trigger this."""
        self._bids.clear()
        self._asks.clear()
        self._orders.clear()
        self.book_valid = True
        self.invalid_reason = ""

    def mark_invalid(self, reason: str) -> None:
        self.book_valid = False
        if not self.invalid_reason:
            self.invalid_reason = reason

    def add(self, order_id: int, side: str, price: float, size: float) -> None:
        if side not in {"A", "B"} or price <= 0 or size <= 0:
            return
        self._orders[order_id] = (side, price, size)
        self._add_level(side, price, size)

    def cancel(self, order_id: int, size: float | None = None) -> None:
        """Remove a resting order. ``size`` is optional; if omitted, cancel all."""
        if order_id not in self._orders:
            return
        old_side, old_price, old_size = self._orders[order_id]
        cancel_size = old_size if size is None else size
        self._sub_level(old_side, old_price, cancel_size)
        remaining = old_size - cancel_size
        if remaining <= 0:
            del self._orders[order_id]
        else:
            self._orders[order_id] = (old_side, old_price, remaining)

    def modify(
        self,
        order_id: int,
        new_side: str,
        new_price: float,
        new_size: float,
    ) -> None:
        """Full-order replace: move volume from old (side, price) to new."""
        if order_id in self._orders:
            old_side, old_price, old_size = self._orders[order_id]
            self._sub_level(old_side, old_price, old_size)
            use_side = old_side if new_side == "N" else new_side
        else:
            use_side = new_side
        if use_side not in {"A", "B"} or new_price <= 0 or new_size <= 0:
            self._orders.pop(order_id, None)
            return
        self._orders[order_id] = (use_side, new_price, new_size)
        self._add_level(use_side, new_price, new_size)

    def apply_fill(
        self,
        order_id: int,
        trade_price: float,
        size: float,
    ) -> tuple[str, float, float] | None:
        """Decrement book levels after a fill. Returns the resting order's
        (side, stored_price, stored_size_before_fill) for the caller to emit.

        Decrement logic: prefer the level at ``trade_price`` (the authoritative
        fill price), fall back to the stored resting price only if the real
        trade level is not present in our book — this keeps strategy-leg M
        quirks from corrupting real market levels.
        """
        if order_id not in self._orders:
            return None
        resting_side, resting_price, resting_size = self._orders[order_id]
        levels = self._bids if resting_side == "B" else self._asks
        key_trade = -trade_price if resting_side == "B" else trade_price
        key_resting = -resting_price if resting_side == "B" else resting_price
        level_key = key_trade if key_trade in levels else key_resting
        if level_key in levels:
            levels[level_key] = levels.get(level_key, 0.0) - size
            if levels[level_key] <= 0.0:
                del levels[level_key]

        remaining = resting_size - size
        if remaining <= 0:
            del self._orders[order_id]
        else:
            self._orders[order_id] = (resting_side, resting_price, remaining)
        return (resting_side, resting_price, resting_size)

    # ---- helpers --------------------------------------------------------

    def _add_level(self, side: str, price: float, size: float) -> None:
        levels = self._bids if side == "B" else self._asks
        key = -price if side == "B" else price
        levels[key] = levels.get(key, 0.0) + size

    def _sub_level(self, side: str, price: float, size: float) -> None:
        levels = self._bids if side == "B" else self._asks
        key = -price if side == "B" else price
        new_val = levels.get(key, 0.0) - size
        if new_val <= 0.0:
            levels.pop(key, None)
        else:
            levels[key] = new_val
