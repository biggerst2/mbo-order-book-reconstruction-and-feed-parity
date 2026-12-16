"""Feed-neutral canonical event model.

The Databento adapter and the Rithmic adapter both emit rows matching the
schema in :mod:`canonical.schema`. Features are built against those rows —
never against the vendor-native records — so the same feature code is
feed-agnostic by construction.
"""
