"""Computing-tier decisions for already mapped groups."""

import math


def select_tier(score: float | None, threshold: float,
                residency: str) -> str:
    """Return A or D, respecting fixed assignments and cross-tier residency.

    For a cross-tier group, analogue is chosen strictly above the threshold;
    equality chooses digital. ``DUAL`` is an alias for ``CROSS_TIER``.
    Fixed assignments use their specified tier.
    """
    mode = residency.upper()
    if mode == "A_ONLY":
        return "A"
    if mode == "D_ONLY":
        return "D"
    if mode not in {"CROSS_TIER", "DUAL"}:
        raise ValueError(f"unknown residency: {residency!r}")
    if score is None or isinstance(score, bool) or not math.isfinite(score):
        raise ValueError("cross-tier score must be finite")
    if isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return "A" if score > threshold else "D"
