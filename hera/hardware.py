"""Shared HERA matrix-computation costs, in seconds and joules."""

from dataclasses import dataclass
import math


def _nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _count(value: int, name: str) -> int:
    _nonnegative(value, name)
    if int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True)
class HeraHardware:
    """Hardware parameters for HERA cost calculations.

    Matrix weights are packed at four bits per weight. A multiply-add counts
    as two operations. Analogue event counts come from each task's placement.
    """

    dcnm_peak_ops_s: float = 1.12e12
    acim_event_s: float = 20e-9
    acim_group_power_W: float = 0.09324
    rram_read_B_s: float = 64e9
    dcnm_J_op: float = 0.28e-12
    weight_read_J_bit: float = 0.2e-12
    config_J: float = 2.1e-9
    weight_bits: int = 4
    ops_per_mac: int = 2
    group_columns: int = 32
    gpc_tops_per_watt: float = 0.019
    max_analogue_groups: int = 56

    def __post_init__(self) -> None:
        for name in ("dcnm_peak_ops_s", "acim_event_s", "rram_read_B_s",
                     "gpc_tops_per_watt"):
            value = getattr(self, name)
            _nonnegative(value, name)
            if value == 0:
                raise ValueError(f"{name} must be positive")
        for name in ("acim_group_power_W", "dcnm_J_op",
                     "weight_read_J_bit", "config_J"):
            _nonnegative(getattr(self, name), name)
        for name in ("weight_bits", "ops_per_mac", "group_columns",
                     "max_analogue_groups"):
            if _count(getattr(self, name), name) == 0:
                raise ValueError(f"{name} must be positive")


DEFAULT_HARDWARE = HeraHardware()


@dataclass(frozen=True)
class Cost:
    latency_s: float
    energy_j: float

    def __post_init__(self) -> None:
        _nonnegative(self.latency_s, "latency_s")
        _nonnegative(self.energy_j, "energy_j")


def digital_cost(weights: int, u: float,
                 hardware: HeraHardware = DEFAULT_HARDWARE) -> Cost:
    """Cost of one matrix invocation with weight reuse ``u``.

    A nonempty invocation reads packed weights once and incurs one
    configuration cost. Compute and weight-read times are added.
    """
    weights = _count(weights, "weights")
    _nonnegative(u, "u")
    if weights == 0 or u == 0:
        return Cost(0.0, 0.0)
    packed_bytes = (weights * hardware.weight_bits + 7) // 8
    operations = hardware.ops_per_mac * weights * u
    return Cost(
        operations / hardware.dcnm_peak_ops_s
        + packed_bytes / hardware.rram_read_B_s,
        operations * hardware.dcnm_J_op
        + packed_bytes * 8 * hardware.weight_read_J_bit
        + hardware.config_J,
    )


def analogue_cost(u: float, serial_events: int, active_events: int,
                  hardware: HeraHardware = DEFAULT_HARDWARE) -> Cost:
    """Cost from event counts in a task's physical analogue placement.

    ``serial_events`` determines latency per input vector; ``active_events``
    counts all active groups contributing energy per vector. Pipeline
    composition across multiple operators is handled by the task adapter.
    """
    _nonnegative(u, "u")
    serial_events = _count(serial_events, "serial_events")
    active_events = _count(active_events, "active_events")
    return Cost(
        u * serial_events * hardware.acim_event_s,
        u * active_events * hardware.acim_event_s * hardware.acim_group_power_W,
    )
