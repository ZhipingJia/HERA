"""Fig. 2e/f efficiency sweeps along spatial and arithmetic-intensity paths."""

import csv
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from hera.hardware import DEFAULT_HARDWARE, HeraHardware


SPATIAL_KNOTS = ((1.0, 1.0), (2.0, 32.0), (4.0, 1792.0),
                 (64.0, 192.0), (576.0, 32.0))
SPATIAL_U = 2.0
INTENSITY_R = 80.0
INTENSITY_C = 512.0


@lru_cache(maxsize=1)
def _rc_path() -> PchipInterpolator:
    r, c = np.asarray(SPATIAL_KNOTS[2:], dtype=float).T
    return PchipInterpolator(np.log(r), np.log(r * c))


def columns_at_rows(r: float) -> float:
    """Column count on the figure's specified R/C workload path."""
    if not math.isfinite(r) or not 1 <= r <= 576:
        raise ValueError("the Fig. 2e workload path requires 1 <= R <= 576")
    for rk, ck in SPATIAL_KNOTS:
        if r == rk:
            return ck
    if r >= 4:
        return float(np.exp(_rc_path()(np.log(r))) / r)
    rk, ck = np.asarray(SPATIAL_KNOTS[:3], dtype=float).T
    return float(10 ** np.interp(np.log10(r), np.log10(rk), np.log10(ck)))


def model(r: float, c: float, u: float,
          hardware: HeraHardware = DEFAULT_HARDWARE) -> dict:
    """Evaluate the tier-level energy model at one analytical workload.

    Figure 2 interpolates workload dimensions. Its weight-transfer term uses
    the analytical bit count R*C*b; task adapters instead round the storage
    of concrete integer-sized weight matrices to packed whole bytes.
    """
    for name, value in (("r", r), ("c", c), ("u", u)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    operations = hardware.ops_per_mac * r * c * u
    groups = math.ceil(c / hardware.group_columns)
    power = groups * hardware.acim_group_power_W
    acim_energy = power * u * hardware.acim_event_s
    weight_energy = r * c * hardware.weight_bits * hardware.weight_read_J_bit
    compute_energy = operations * hardware.dcnm_J_op
    dcnm_energy = weight_energy + compute_energy + hardware.config_J
    acim = operations / acim_energy / 1e12 / hardware.gpc_tops_per_watt
    dcnm = operations / dcnm_energy / 1e12 / hardware.gpc_tops_per_watt
    return dict(
        R=float(r), C=float(c), RC=float(r*c), U=float(u),
        arithmetic_intensity_ops_per_byte=hardware.ops_per_mac * 8 * u / hardware.weight_bits,
        operations=operations, ACIM_power_W=power, ACIM_energy_J=acim_energy,
        DCNM_weight_energy_J=weight_energy, DCNM_compute_energy_J=compute_energy,
        DCNM_control_energy_J=hardware.config_J, DCNM_energy_J=dcnm_energy,
        ACIM_over_GPC=acim, DCNM_over_GPC=dcnm, GPC_over_GPC=1.0,
        envelope_numeric_max=max(acim, dcnm, 1.0), group_count=groups,
        column_utilization=c/(hardware.group_columns*groups),
        exceeds_56_groups=groups > hardware.max_analogue_groups,
    )


def spatial_samples(hardware: HeraHardware = DEFAULT_HARDWARE) -> list[dict]:
    """Evaluate aligned C=32*k samples and the scalar endpoint."""
    points = {}
    for lo, hi in ((2.0, 4.0), (4.0, 576.0)):
        for k in range(1, hardware.max_analogue_groups + 1):
            c = float(hardware.group_columns*k)
            exact = [r for r, ck in SPATIAL_KNOTS if ck == c and lo <= r <= hi]
            r = exact[0] if exact else brentq(
                lambda x: columns_at_rows(x)-c, lo, hi, xtol=1e-12)
            points[r] = c
    points.update(dict(SPATIAL_KNOTS))
    return [model(r, points[r], SPATIAL_U, hardware) for r in sorted(points)]


def intensity_samples(hardware: HeraHardware = DEFAULT_HARDWARE) -> tuple[list[dict], float]:
    """Evaluate U=1..1024 and the tier crossing; the plotted domain is I=4..128."""
    def difference(u):
        value = model(INTENSITY_R, INTENSITY_C, u, hardware)
        return value["ACIM_over_GPC"] - value["DCNM_over_GPC"]

    crossing_u = brentq(difference, 1.0, 64.0, xtol=1e-13)
    us = sorted(set([float(u) for u in range(1, 1025)] + [crossing_u]))
    rows = [model(INTENSITY_R, INTENSITY_C, u, hardware) for u in us]
    return rows, hardware.ops_per_mac*8*crossing_u/hardware.weight_bits


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path) -> dict:
    """Write efficiency-sweep data and summary."""
    output_dir = Path(output_dir)
    e = spatial_samples()
    f, crossing = intensity_samples()
    if max(r["group_count"] for r in e) != DEFAULT_HARDWARE.max_analogue_groups:
        raise AssertionError("spatial scan resource budget mismatch")
    if any(r["column_utilization"] != 1 for r in e[1:]):
        raise AssertionError("non-scalar samples must fill complete column groups")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "fig2e.csv", e)
    _write_csv(output_dir / "fig2f.csv", f)
    anchors = [model(r, c, SPATIAL_U) for r, c in SPATIAL_KNOTS]
    _write_csv(output_dir / "spatial_knots.csv", anchors)
    summary = dict(
        experiment="fig2", hardware=asdict(DEFAULT_HARDWARE),
        spatial_samples=len(e), intensity_samples=len(f),
        spatial_U=SPATIAL_U, intensity_R=INTENSITY_R, intensity_C=INTENSITY_C,
        plotted_intensity_range=[4, 128], numerical_U_range=[1, 1024],
        spatial_anchors=anchors,
        intensity_at_128=model(INTENSITY_R, INTENSITY_C, 32),
        intensity_crossing_ops_per_byte=crossing,
        envelope="pointwise numerical maximum",
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return summary
