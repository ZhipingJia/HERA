"""Affinity and dynamic-scheduling scores shared by the task adapters."""

from collections.abc import Iterable
import math
from statistics import mean


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def regularizer(kappas: Iterable[float], scale: float = 1.0) -> float:
    """Return ``scale * mean(kappa)``."""
    values = tuple(kappas)
    if not values:
        raise ValueError("kappas must contain at least one value")
    _finite(scale, "scale")
    if scale < 0:
        raise ValueError("scale must be nonnegative")
    for value in values:
        _finite(value, "kappa")
        if value < 0:
            raise ValueError("kappa must be nonnegative")
    return scale * mean(values)


def normalized_benefit(delta_t_s: float, delta_e_j: float,
                       reference_t_s: float, reference_e_j: float) -> float:
    """First-order approximation to normalized EDP benefit: delta_T/T0 + delta_E/E0.

    Positive deltas represent savings from analogue computation; T0 and E0
    are the task's reference latency and energy.
    """
    for name, value in (("delta_t_s", delta_t_s), ("delta_e_j", delta_e_j),
                        ("reference_t_s", reference_t_s),
                        ("reference_e_j", reference_e_j)):
        _finite(value, name)
    if reference_t_s <= 0 or reference_e_j <= 0:
        raise ValueError("reference latency and energy must be positive")
    return delta_t_s / reference_t_s + delta_e_j / reference_e_j


def affinity_score(mean_benefit: float, mean_risk: float) -> float:
    """Offline score: ratio of mean benefit to mean regularized risk.

    Both means use the caller's calibration workloads. The score preserves
    the sign of the benefit.
    """
    _finite(mean_benefit, "mean_benefit")
    _finite(mean_risk, "mean_risk")
    if mean_risk <= 0:
        raise ValueError("mean_risk must be positive")
    return mean_benefit / mean_risk


def scheduling_score(u: float, delta_t_s: float, delta_e_j: float,
                     kappa: float, epsilon: float,
                     reference_t_s: float, reference_e_j: float) -> float:
    """Online score B(U) / [U * (kappa + epsilon)] for a nonempty call."""
    for name, value in (("u", u), ("kappa", kappa), ("epsilon", epsilon)):
        _finite(value, name)
    if u <= 0:
        raise ValueError("u must be positive; skip zero-work invocations")
    if kappa < 0 or epsilon < 0:
        raise ValueError("kappa and epsilon must be nonnegative")
    benefit = normalized_benefit(delta_t_s, delta_e_j,
                                 reference_t_s, reference_e_j)
    return affinity_score(benefit, u * (kappa + epsilon))
