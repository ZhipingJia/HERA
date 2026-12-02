"""Mask R-CNN affinity and scheduling from operator traces and risk inputs."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from hera.affinity import affinity_score, normalized_benefit, regularizer, scheduling_score
from hera.hardware import DEFAULT_HARDWARE, analogue_cost, digital_cost
from hera.scheduling import select_tier


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "mask_rcnn"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_traces(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class FrozenMaskModel:
    """Cost model for the fixed 41-operator, 26-group inventory."""

    def __init__(self, data_dir: Path = DATA_DIR, hardware=DEFAULT_HARDWARE):
        self.data_dir = Path(data_dir)
        self.hardware = hardware
        self.preset = _read_json(self.data_dir / "paper_preset.json")
        self.operators = {row["id"]: row for row in self.preset["operators"]}
        self.groups = {row["id"]: row for row in self.preset["groups"]}
        self.operator_groups = {
            operator: group["id"]
            for group in self.groups.values()
            for operator in group["operators"]
        }
        self.epsilon = regularizer(
            [group["kappa"] for group in self.groups.values()],
            scale=self.preset["epsilon_scale"],
        )
        self.threshold = self.preset["threshold"]
        self.calibration = _read_traces(self.data_dir / "calibration_traces.jsonl.gz")
        self.validation = _read_traces(self.data_dir / "validation_traces.jsonl.gz")
        self.calibration_costs = [self.frame_cost(frame["calls"]) for frame in self.calibration]
        self.reference_t_s = mean(
            sum(group["cost"][0] for group in frame.values())
            for frame in self.calibration_costs
        )
        self.reference_e_j = mean(
            sum(group["cost"][1] for group in frame.values())
            for frame in self.calibration_costs
        )

    def operator_cost(self, operator: str, u: int):
        """Return ACIM time/energy, digital time/energy, digital compute/read time."""
        op = self.operators[operator]
        analogue = analogue_cost(
            u, op["serial_events"], op["active_events"], hardware=self.hardware
        )
        digital = digital_cost(op["weights"], u, hardware=self.hardware)
        compute_s = self.hardware.ops_per_mac * op["weights"] * u / self.hardware.dcnm_peak_ops_s
        packed_bytes = (op["weights"] * self.hardware.weight_bits + 7) // 8
        read_s = packed_bytes / self.hardware.rram_read_B_s if u else 0.0
        return [
            analogue.latency_s, analogue.energy_j,
            digital.latency_s, digital.energy_j, compute_s, read_s,
        ]

    def pipeline_time(self, u: int):
        """Four mask convolutions pipeline complete RoIs on distinct Tiles."""
        vectors_per_roi = self.preset["u_per_roi_deconvolution"]
        if u % vectors_per_roi:
            raise ValueError("Mask-convolution U must represent complete RoIs")
        if not u:
            return 0.0
        stages = [
            vectors_per_roi * self.operators[operator]["serial_events"]
            * self.hardware.acim_event_s
            for operator in self.preset["mask_conv_pipeline_operators"]
        ]
        return sum(stages) + (u // vectors_per_roi - 1) * max(stages)

    def group_cost(self, group_id: str, u: int):
        parts = [self.operator_cost(operator, u) for operator in self.groups[group_id]["operators"]]
        cost = [sum(part[index] for part in parts) for index in range(6)]
        if group_id == self.preset["mask_conv_group"]:
            cost[0] = self.pipeline_time(u)
        return cost

    def frame_cost(self, calls):
        result = defaultdict(lambda: {"cost": [0.0] * 6, "u_calls": defaultdict(list)})
        for operator, u in calls:
            group = result[self.operator_groups[operator]]
            group["u_calls"][operator].append(u)
            for index, value in enumerate(self.operator_cost(operator, u)):
                group["cost"][index] += value
        for group_id, group in result.items():
            sequences = {tuple(values) for values in group["u_calls"].values()}
            if len(sequences) != 1:
                raise ValueError(f"Inconsistent member workloads in {group_id}")
            group["u"] = sum(next(iter(sequences)))
            if group_id == self.preset["mask_conv_group"]:
                group["cost"][0] = self.pipeline_time(group["u"])
        return dict(result)

    def score(self, group_id: str, u: int, cost=None):
        if u == 0:
            return None
        a_t, a_e, d_t, d_e, *_ = self.group_cost(group_id, u) if cost is None else cost
        return scheduling_score(
            u, d_t - a_t, d_e - a_e, self.groups[group_id]["kappa"], self.epsilon,
            self.reference_t_s, self.reference_e_j,
        )

    def tier(self, group_id: str, u: int, cost=None):
        if u == 0:
            return "SKIP"
        return select_tier(
            self.score(group_id, u, cost), self.threshold,
            self.groups[group_id]["paper_residency"],
        )

    def affinity_rows(self):
        rows = []
        for group_id, group in self.groups.items():
            values = [frame[group_id] for frame in self.calibration_costs]
            benefits = [
                normalized_benefit(
                    row["cost"][2] - row["cost"][0],
                    row["cost"][3] - row["cost"][1],
                    self.reference_t_s, self.reference_e_j,
                )
                for row in values
            ]
            risks = [row["u"] * (group["kappa"] + self.epsilon) for row in values]
            scores = [self.score(group_id, row["u"], row["cost"]) for row in values]
            rows.append({
                "group": group_id,
                "operators": "|".join(group["operators"]),
                "kappa": group["kappa"], "epsilon": self.epsilon,
                "affinity": affinity_score(mean(benefits), mean(risks)),
                "residency": group["paper_residency"],
                "digital_lower_edp_all": all(
                    row["cost"][2] * row["cost"][3] < row["cost"][0] * row["cost"][1]
                    for row in values
                ),
                "u_min": min(row["u"] for row in values),
                "u_max": max(row["u"] for row in values),
                "score_min": min(scores), "score_max": max(scores),
                "mean_analogue_latency_s": mean(row["cost"][0] for row in values),
                "mean_analogue_energy_j": mean(row["cost"][1] for row in values),
                "mean_digital_latency_s": mean(row["cost"][2] for row in values),
                "mean_digital_energy_j": mean(row["cost"][3] for row in values),
            })
        return rows

    def roi_rows(self):
        frequencies = Counter(frame["roi_count"] for frame in self.validation)
        fixed = Counter(group["paper_residency"] for group in self.groups.values())
        rows = []
        for roi in range(self.preset["roi_limit"] + 1):
            deconv_u = self.preset["u_per_roi_deconvolution"] * roi
            logits_u = self.preset["u_per_roi_logits"] * roi
            deconv_tier = self.tier("O039", deconv_u)
            rows.append({
                "roi_count": roi, "u": deconv_u, "u_logits": logits_u,
                "deconvolution_tier": deconv_tier,
                "logits_tier": self.tier("O040", logits_u),
                "mask_convolutions_tier": "A" if roi else "SKIP",
                "deconvolution_score": self.score("O039", deconv_u),
                "logits_score": self.score("O040", logits_u),
                "threshold": self.threshold,
                "analogue_groups": fixed["A_ONLY"] + (deconv_tier == "A") if roi else fixed["A_ONLY"] - 1,
                "digital_groups": fixed["D_ONLY"] + (deconv_tier == "D") if roi else fixed["D_ONLY"] - 1,
                "skipped_groups": 0 if roi else 3,
                "images": frequencies[roi],
                "fraction": frequencies[roi] / len(self.validation),
            })
        return rows

    def threshold_scan(self):
        """Tabulate calibration and validation routes for all RoI-cut candidates."""
        actual = Counter(frame["roi_count"] for frame in self.validation)
        calibration = Counter(
            frame[self.preset["mask_conv_group"]]["u"] // self.preset["u_per_roi_deconvolution"]
            for frame in self.calibration_costs
        )
        scores = {
            roi: self.score("O039", roi * self.preset["u_per_roi_deconvolution"])
            for roi in range(1, self.preset["roi_limit"] + 1)
        }
        rows = []
        for cut in range(1, self.preset["roi_limit"]):
            threshold = (scores[cut] + scores[cut + 1]) / 2
            routes = {roi: select_tier(score, threshold, "CROSS_TIER") for roi, score in scores.items()}
            rows.append({
                "last_analogue_roi_candidate": cut, "threshold": threshold,
                "calibration_analogue_images": sum(count for roi, count in calibration.items() if roi and routes[roi] == "A"),
                "calibration_digital_images": sum(count for roi, count in calibration.items() if roi and routes[roi] == "D"),
                "validation_analogue_images": sum(count for roi, count in actual.items() if roi and routes[roi] == "A"),
                "validation_digital_images": sum(count for roi, count in actual.items() if roi and routes[roi] == "D"),
                "paper_preset": abs(threshold - self.threshold) < 1e-15,
            })
        return rows

    def capacity(self):
        digital = sum(group["packed_bytes"] for group in self.groups.values() if group["paper_residency"] != "A_ONLY")
        retained = {
            operator for group in self.groups.values()
            if group["paper_residency"] != "D_ONLY" for operator in group["operators"]
        }
        analogue = sum(self.operators[operator]["allocated_cells"] for operator in retained)
        budget = self.preset["capacity"]
        total_digital = digital + budget["reserved_bias_scale_bytes"] + budget["reserved_control_route_bytes"]
        if total_digital > budget["dcnm_total_bytes"] or analogue > budget["acim_total_cells"]:
            raise ValueError("Paper residency exceeds its capacity budget")
        return {
            "digital_weight_bytes": digital, "digital_total_bytes": total_digital,
            "digital_capacity_bytes": budget["dcnm_total_bytes"],
            "analogue_used_cells": analogue, "analogue_capacity_cells": budget["acim_total_cells"],
        }


def _intervals(rows):
    result = []
    for row in rows:
        if result and result[-1]["tier"] == row["tier"]:
            result[-1]["u_max"] = row["u"]
        else:
            result.append({"u_min": row["u"], "u_max": row["u"], "tier": row["tier"]})
    return result


def run(output_dir: Path) -> dict:
    """Compute affinities, mapping and U-dependent routes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = FrozenMaskModel()
    affinity = model.affinity_rows()
    roi = model.roi_rows()
    max_u = model.preset["roi_limit"] * model.preset["u_per_roi_deconvolution"]
    dense_u = [
        {"u": u, "score": model.score("O039", u), "threshold": model.threshold,
         "tier": model.tier("O039", u),
         "physical_roi_workload": u % model.preset["u_per_roi_deconvolution"] == 0}
        for u in range(max_u + 1)
    ]
    modes = dict(Counter(group["paper_residency"] for group in model.groups.values()))
    summary = {
        "schema": "hera.mask_rcnn.result.v1", "hardware": asdict(model.hardware),
        "mapping_mode": "paper_preset", "threshold_mode": "paper_preset",
        "noise_std_codes": model.preset["noise_std_codes"], "modes": modes,
        "epsilon": model.epsilon, "threshold": model.threshold,
        "reference_latency_s": model.reference_t_s, "reference_energy_j": model.reference_e_j,
        "calibration_images": len(model.calibration), "validation_images": len(model.validation),
        "capacity": model.capacity(),
    }
    plan = {
        "schema": "hera.execution_plan.v1", "workload": "mask_rcnn",
        "selection": "paper_preset", "threshold": model.threshold,
        "groups": [
            {"id": group_id, "residency": group["paper_residency"],
             "intervals": _intervals(dense_u) if group_id == "O039" else [],
             "fixed_tier": None if group_id == "O039" else ("A" if group["paper_residency"] == "A_ONLY" else "D")}
            for group_id, group in model.groups.items()
        ],
        "cross_tier_u_definition": "deconvolution U = 196 * RoI count",
        "physical_u_stride": model.preset["u_per_roi_deconvolution"],
        "zero_work": "Skip a group when its U is zero.",
    }
    for name, rows in (("affinity.csv", affinity), ("roi_scan.csv", roi),
                       ("u_scan.csv", dense_u), ("threshold_scan.csv", model.threshold_scan())):
        _write_csv(output_dir / name, rows)
    _write_json(output_dir / "execution_plan.json", plan)
    _write_json(output_dir / "summary.json", summary)
    return summary
