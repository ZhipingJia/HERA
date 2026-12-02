"""PrivateLoRA mapping and routing from group risks and request lengths."""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

from hera.hardware import DEFAULT_HARDWARE, analogue_cost, digital_cost
from hera.affinity import (
    regularizer, normalized_benefit, affinity_score, scheduling_score,
)
from hera.scheduling import select_tier


DATA = Path(__file__).resolve().parents[1] / "data" / "privatelora"
GROUPS = 96


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: object) -> None:
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def _analogue(rows: int, columns: int, u: int) -> dict[str, float]:
    if not 1 <= rows <= 512:
        raise ValueError("This placement requires 1 to 512 active rows")
    events = math.ceil(columns / DEFAULT_HARDWARE.group_columns)
    cost = analogue_cost(u, serial_events=math.ceil(events / 8), active_events=events)
    return {"latency_s": cost.latency_s, "energy_j": cost.energy_j}


def _digital(rows: int, columns: int, u: int) -> dict[str, float]:
    cost = digital_cost(rows * columns, u)
    return {"latency_s": cost.latency_s, "energy_j": cost.energy_j}


def mobile_cost(u: int, tier: str) -> dict[str, float]:
    """Two serial mobile members, each spread over eight Processing Elements."""
    if tier not in ("A", "D"):
        raise ValueError("Tier must be A or D")
    operation = _analogue if tier == "A" else _digital
    members = [operation(256, 512, u), operation(512, 256, u)]
    return {key: sum(member[key] for member in members) for key in members[0]}


def _call_cost(u: int, digital_groups: int) -> dict[str, float]:
    if not 0 <= digital_groups <= GROUPS:
        raise ValueError("Invalid digital-group count")
    analogue, digital = mobile_cost(u, "A"), mobile_cost(u, "D")
    head = _digital(4, 32000, u)
    return {key: (GROUPS - digital_groups) * analogue[key] + digital_groups * digital[key] + head[key]
            for key in analogue}


def reference_request_cost(u: int, generated_tokens: int, prefill_digital: int,
                           decode_digital: int) -> dict[str, float]:
    """Reference-request cost for affinity and scheduling normalization."""
    if u < 1 or generated_tokens < 1:
        raise ValueError("Positive prompt and generated-token counts required")
    prefill = _call_cost(u, prefill_digital)
    decode = _call_cost(1, decode_digital)
    # First generated token is produced by prefill.
    return {key: prefill[key] + (generated_tokens - 1) * decode[key] for key in prefill}


def run(output_dir: Path) -> dict:
    """Compute affinities, residency and U-dependent routes."""
    config = json.loads((DATA / "experiment.json").read_text(encoding="utf-8"))
    group_rows = _rows(DATA / "shared_kappa.csv")
    kappas = {int(row["group"]): float(row["kappa"]) for row in group_rows}
    names = {int(row["group"]): row["name"] for row in group_rows}
    reference = [{"doc_id": int(row["doc_id"]), "U": int(row["U"]),
                  "generated_tokens": int(row["generated_tokens"]),
                  "weight": float(row["weight"]), "split": row["split"]}
                 for row in _rows(DATA / "calibration_reference.csv")]
    requests = [{key: int(value) for key, value in row.items()}
                for row in _rows(DATA / "request_lengths.csv")]
    if sorted(kappas) != list(range(GROUPS)) or len(reference) != 48 or len(requests) != 1319:
        raise ValueError("Incomplete paper inputs")
    if not math.isclose(sum(row["weight"] for row in reference), 1.0, abs_tol=1e-10):
        raise ValueError("Reference weights do not sum to one")
    epsilon = regularizer(list(kappas.values()), scale=1.0)
    ref_count = len(config["reference_group_indices"])
    reference_costs = [(row["weight"], reference_request_cost(row["U"], row["generated_tokens"], ref_count, ref_count))
                       for row in reference]
    reference_t = sum(weight * cost["latency_s"] for weight, cost in reference_costs)
    reference_e = sum(weight * cost["energy_j"] for weight, cost in reference_costs)

    def deltas(u: int) -> tuple[float, float]:
        analogue, digital = mobile_cost(u, "A"), mobile_cost(u, "D")
        return digital["latency_s"] - analogue["latency_s"], digital["energy_j"] - analogue["energy_j"]

    def benefit(u: int) -> float:
        dt, de = deltas(u)
        return normalized_benefit(dt, de, reference_t, reference_e)

    train = [row for row in reference if row["split"] == "train"]
    if len(train) != 30:
        raise ValueError("Expected the fixed 30-document calibration training split")
    train_mass = sum(row["weight"] for row in train)
    mean_benefit = sum(row["weight"] / train_mass *
                       (benefit(row["U"]) + (row["generated_tokens"] - 1) * benefit(1))
                       for row in train)
    mean_vectors = sum(row["weight"] / train_mass * (row["U"] + row["generated_tokens"] - 1)
                       for row in train)
    affinity = {group: affinity_score(mean_benefit, mean_vectors * (kappas[group] + epsilon))
                for group in range(GROUPS)}
    ranked = sorted(affinity, key=lambda group: (affinity[group], group))
    capacity = dict(config["capacity"])
    reservations = sum(capacity[key] for key in
                       ("tokenizer_reserved_bytes", "metadata_reserved_bytes", "head_bytes"))
    slots = (capacity["capacity_bytes"] - reservations) // capacity["packed_mobile_bytes"]
    stored = sorted(ranked[:slots])
    mapping = {"cross_tier": stored, "acim_only": [g for g in range(GROUPS) if g not in stored],
               "dcnm_only": []}
    capacity.update(digital_mobile_count=slots,
                    digital_used_bytes=reservations + slots * capacity["packed_mobile_bytes"],
                    digital_free_bytes=capacity["capacity_bytes"] - reservations - slots * capacity["packed_mobile_bytes"],
                    analog_used_cells=GROUPS * 262144)
    capacity["feasible"] = capacity["digital_free_bytes"] >= 0 and capacity["analog_used_cells"] <= capacity["analog_available_cells"]
    if slots != 10 or not capacity["feasible"]:
        raise ValueError("Paper capacity budget is not feasible")

    def score(group: int, u: int) -> float:
        dt, de = deltas(u)
        return scheduling_score(u, dt, de, kappas[group], epsilon, reference_t, reference_e)

    u_min, u_max = min(row["U"] for row in requests), max(row["U"] for row in requests)
    preset = config["threshold"]
    desired = [(1, preset["decode_digital_count"]),
               (u_min, preset["prefill_min_U_digital_count"]),
               (u_max, preset["prefill_max_U_digital_count"])]
    lower = max(score(ranked[count - 1], u) for u, count in desired)
    upper = min(score(ranked[count], u) for u, count in desired)
    if lower >= upper:
        raise ValueError("Paper route-count preset has no feasible common threshold")
    threshold = (lower + upper) / 2
    routes, intervals = [], []
    for u in range(1, 2049):
        digital = [group for group in range(GROUPS)
                   if select_tier(score(group, u), threshold,
                                  "CROSS_TIER" if group in stored else "A_ONLY") == "D"]
        row = {"U": u, "ACIM": GROUPS - len(digital), "DCNM": len(digital), "dcnm_indices": digital}
        routes.append(row)
        if intervals and intervals[-1]["dcnm_indices"] == digital:
            intervals[-1]["U_max"] = u
        else:
            intervals.append({"U_min": u, "U_max": u, "ACIM": row["ACIM"],
                              "DCNM": row["DCNM"], "dcnm_indices": digital})
    prefill = []
    for interval in intervals:
        lo, hi = max(u_min, interval["U_min"]), min(u_max, interval["U_max"])
        if lo <= hi:
            count = sum(lo <= row["U"] <= hi for row in requests)
            prefill.append({"U_min": lo, "U_max": hi, "ACIM": interval["ACIM"],
                            "DCNM": interval["DCNM"], "requests": count,
                            "percent": 100 * count / len(requests)})
    reference_result = {"latency_s": reference_t, "energy_j": reference_e,
                        "weighted_trace_count": 48, "affinity_train_count": 30,
                        "mean_training_vectors": mean_vectors}
    selection = {"kind": preset["selection"], "method": preset["method"],
                 "lower_inclusive": lower, "upper_exclusive": upper}
    execution_plan = {"schema": "hera.privatelora.execution-plan.v1", "noise_std_codes": 12,
                      "hardware": asdict(DEFAULT_HARDWARE),
                      "checkpoint_sha256": config["checkpoint_sha256"], "head_tier": "D",
                      "u_domain": [1, 2048], "mapping": mapping, "capacity": capacity,
                      "epsilon": epsilon, "normalized_threshold": threshold,
                      "score_definition": "(delta_t/reference_t + delta_e/reference_e) / (U * (kappa_g + epsilon))",
                      "threshold_selection": selection, "reference": reference_result,
                      "prefill_routes": {str(row["U"]): row["dcnm_indices"] for row in routes},
                      "decode_dcnm_indices": routes[0]["dcnm_indices"],
                      "scope": config["workload_scope"]}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    affinity_rows = [{"index": group, "name": names[group], "kappa": kappas[group], "epsilon": epsilon,
                     "affinity": affinity[group], "rank": ranked.index(group) + 1,
                     "residency": "CROSS_TIER" if group in stored else "A_ONLY"}
                    for group in range(GROUPS)]
    _write_csv(output_dir / "affinity.csv", affinity_rows)
    _write_csv(output_dir / "routes_U1_2048.csv", routes)
    _write_csv(output_dir / "prefill_segments.csv", prefill)
    _write_json(output_dir / "mapping.json", {"mapping": mapping, "capacity": capacity, "head_tier": "D"})
    _write_json(output_dir / "execution_plan.json", execution_plan)
    summary = {"experiment": "privatelora", "hardware": asdict(DEFAULT_HARDWARE),
               "noise_std_codes": 12, "requests": len(requests), "epsilon": epsilon,
               "normalized_threshold": threshold, "threshold_selection": selection,
               "reference": reference_result, "mapping": mapping, "capacity": capacity,
               "intervals": intervals, "prefill": prefill,
               "scope": config["workload_scope"], "accuracy_evaluated": False}
    _write_json(output_dir / "summary.json", summary)
    return summary
