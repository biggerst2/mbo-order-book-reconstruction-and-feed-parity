"""Per-price-level order book driven by Rithmic ``order_book`` (template 156)
events.

This is a sibling to :class:`canonical.rithmic_dbo_event_builder._DboOrderBook`,
not a replacement. The two books describe the same market at different
granularities:

* ``_DboOrderBook``  — per-order state, driven by ``depth_by_order`` deltas.
  Keeps `_orders[exchange_order_id] -> (side, price, size, priority)`.
  Used by existing event-rate counters (ofi/dofi/aggression_ratio).

* ``_LevelOrderBook`` (this module) — per-level aggregate state, driven by
  ``order_book`` SOLO/BEGIN/MIDDLE/END/SNAPSHOT_IMAGE/CLEAR_ORDER_BOOK
  messages. Each level is `(total_size, n_orders)` at a price.

Per P7.9.1 audit, smooth5 BBO size features require the level-aggregate view.
The DBO-only reconstruction was missing 63% of relevant Rithmic records and
produced a crossed book; this module restores correctness.

Design:

* Bid side keyed by price (sorted descending via ``SortedDict`` with
  ``-price`` keys, same convention as ``_DboOrderBook``).
* Ask side keyed by price (sorted ascending).
* ``apply_level`` replaces a level state. ``size == 0`` deletes the level.
* ``apply_snapshot`` atomically replaces the entire side(s) per a
  SNAPSHOT_IMAGE record.
* ``reset`` clears both sides (CLEAR_ORDER_BOOK) and sets ``valid = False``
  until the next SNAPSHOT_IMAGE or sustained activity.

Public read API mirrors ``_DboOrderBook`` plus size-aware methods:

* ``best_bid()`` / ``best_ask()`` — best price (0.0 if empty)
* ``best_bid_size()`` / ``best_ask_size()`` — aggregate size at best level
* ``best_bid_n_orders()`` / ``best_ask_n_orders()`` — count of orders at best
* ``top_n_bid_levels(n)`` / ``top_n_ask_levels(n)`` — list of (price, size, n_orders)
"""
from __future__ import annotations

from sortedcontainers import SortedDict


class _LevelOrderBook:
    """Price-level aggregate book, driven by Rithmic OrderBook messages."""

    def __init__(self) -> None:
        # Bid side keyed by ``-price`` so ``peekitem(0)`` gives the highest bid.
        self._bids: SortedDict = SortedDict()
        # Ask side keyed by ``price`` so ``peekitem(0)`` gives the lowest ask.
        self._asks: SortedDict = SortedDict()
        # Track validity: starts as False (no SNAPSHOT_IMAGE seen) → True after
        # SNAPSHOT_IMAGE; flips back to False on NO_BOOK / CLEAR_ORDER_BOOK
        # until the next SNAPSHOT_IMAGE.
        self.valid: bool = False
        # Diagnostic counters
        self.n_solo_applied: int = 0
        self.n_begin_applied: int = 0
        self.n_middle_applied: int = 0
        self.n_end_applied: int = 0
        self.n_snapshots_applied: int = 0
        self.n_clears: int = 0
        self.n_no_book: int = 0
        self.n_level_deletes: int = 0
        self.n_level_replaces: int = 0

    # ---- public read API ----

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

    def best_bid_size(self) -> float:
        if not self._bids:
            return 0.0
        _key, (size, _n) = self._bids.peekitem(0)
        return float(size)

    def best_ask_size(self) -> float:
        if not self._asks:
            return 0.0
        _key, (size, _n) = self._asks.peekitem(0)
        return float(size)

    def best_bid_n_orders(self) -> int:
        if not self._bids:
            return 0
        _key, (_size, n) = self._bids.peekitem(0)
        return int(n)

    def best_ask_n_orders(self) -> int:
        if not self._asks:
            return 0
        _key, (_size, n) = self._asks.peekitem(0)
        return int(n)

    def top_n_bid_levels(self, n: int) -> list[tuple[float, float, int]]:
        """Return up to ``n`` highest-price bid levels as ``(price, size, n_orders)``."""
        out: list[tuple[float, float, int]] = []
        for i, (neg_price, (size, n_orders)) in enumerate(self._bids.items()):
            if i >= n:
                break
            out.append((-float(neg_price), float(size), int(n_orders)))
        return out

    def top_n_ask_levels(self, n: int) -> list[tuple[float, float, int]]:
        """Return up to ``n`` lowest-price ask levels as ``(price, size, n_orders)``."""
        out: list[tuple[float, float, int]] = []
        for i, (price, (size, n_orders)) in enumerate(self._asks.items()):
            if i >= n:
                break
            out.append((float(price), float(size), int(n_orders)))
        return out

    def n_bid_levels(self) -> int:
        return len(self._bids)

    def n_ask_levels(self) -> int:
        return len(self._asks)

    # ---- mutations ----

    def reset(self) -> None:
        """CLEAR_ORDER_BOOK: clear both sides and mark book invalid."""
        self._bids.clear()
        self._asks.clear()
        self.valid = False
        self.n_clears += 1

    def mark_no_book(self) -> None:
        """NO_BOOK: venue is in no-book state. Clear and invalidate."""
        self._bids.clear()
        self._asks.clear()
        self.valid = False
        self.n_no_book += 1

    def apply_snapshot(
        self,
        bid_levels: list[tuple[float, int, int]] | None = None,
        ask_levels: list[tuple[float, int, int]] | None = None,
    ) -> None:
        """SNAPSHOT_IMAGE: atomically replace one or both sides.

        Each level is ``(price, size, n_orders)``. ``size == 0`` levels are
        skipped (snapshot of an empty level is meaningless).

        Per P7.9.1, SNAPSHOT_IMAGE has presence_bits indicating which side(s)
        the snapshot covers. Caller must pass only the present side(s).
        """
        if bid_levels is not None:
            self._bids.clear()
            for price, size, n_orders in bid_levels:
                if price > 0 and size > 0:
                    self._bids[-float(price)] = (int(size), int(n_orders))
        if ask_levels is not None:
            self._asks.clear()
            for price, size, n_orders in ask_levels:
                if price > 0 and size > 0:
                    self._asks[float(price)] = (int(size), int(n_orders))
        self.valid = True
        self.n_snapshots_applied += 1

    def apply_level(
        self,
        side: str,
        price: float,
        size: int,
        n_orders: int,
        update_kind: str = "SOLO",
    ) -> None:
        """SOLO/BEGIN/MIDDLE/END level update.

        Per P7.9.1:
          - ``size > 0``: replace level state with ``(size, n_orders)``.
          - ``size == 0``: delete the level entirely.

        ``side`` is ``"B"`` or ``"A"``. ``price`` must be > 0.
        """
        if side not in ("B", "A") or price <= 0:
            return
        levels = self._bids if side == "B" else self._asks
        key = -float(price) if side == "B" else float(price)
        if size <= 0:
            if key in levels:
                del levels[key]
                self.n_level_deletes += 1
        else:
            levels[key] = (int(size), int(n_orders))
            self.n_level_replaces += 1

        if update_kind == "SOLO":
            self.n_solo_applied += 1
        elif update_kind == "BEGIN":
            self.n_begin_applied += 1
        elif update_kind == "MIDDLE":
            self.n_middle_applied += 1
        elif update_kind == "END":
            self.n_end_applied += 1

    # ---- diagnostics ----

    def is_crossed(self) -> bool:
        """True if best_bid >= best_ask (sign of corruption)."""
        if not self._bids or not self._asks:
            return False
        return self.best_bid() >= self.best_ask()

    def stats(self) -> dict:
        return {
            "valid": self.valid,
            "n_bid_levels": self.n_bid_levels(),
            "n_ask_levels": self.n_ask_levels(),
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "best_bid_size": self.best_bid_size(),
            "best_ask_size": self.best_ask_size(),
            "is_crossed": self.is_crossed(),
            "n_solo_applied": self.n_solo_applied,
            "n_begin_applied": self.n_begin_applied,
            "n_middle_applied": self.n_middle_applied,
            "n_end_applied": self.n_end_applied,
            "n_snapshots_applied": self.n_snapshots_applied,
            "n_clears": self.n_clears,
            "n_no_book": self.n_no_book,
            "n_level_deletes": self.n_level_deletes,
            "n_level_replaces": self.n_level_replaces,
        }
