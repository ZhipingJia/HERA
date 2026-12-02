"""VGG16 affinities and mapping-prefix costs from fixed group risk measurements.

Matrix costs use the shared hardware profile and convolution dependencies.
"""

import csv
import json
import math
from pathlib import Path

from hera.affinity import affinity_score, normalized_benefit, regularizer
from hera.hardware import DEFAULT_HARDWARE, analogue_cost, digital_cost


DATA = Path(__file__).resolve().parents[1] / "data" / "vgg16"


def convolution_pipeline_completion(height, width, stage_times):
    """Raster-ordered same-size 3x3 stages, stride one and padding one.

    Stages occupy distinct hardware. A downstream pixel waits for its input
    window; all input pixels of the first stage are already available.
    """
    if height < 1 or width < 1 or not stage_times:
        raise ValueError("Positive image dimensions and at least one stage required")
    previous = None
    for stage_time in stage_times:
        if not math.isfinite(stage_time) or stage_time <= 0:
            raise ValueError("Stage times must be finite and positive")
        current = [0.0] * (height * width)
        for row in range(height):
            for col in range(width):
                index = row * width + col
                ready = 0.0 if previous is None else max(
                    previous[r * width + c]
                    for r in range(max(0, row - 1), min(height, row + 2))
                    for c in range(max(0, col - 1), min(width, col + 2))
                )
                current[index] = max(current[index - 1] if index else 0.0, ready) + stage_time
        previous = current
    return previous[-1]


def calculate(inputs, hardware=DEFAULT_HARDWARE):
    occupancy = [[0] * inputs["pes_per_tile"] for _ in range(7)]
    layers = []
    for layer in inputs["layers"]:
        rows, cols, u, tile = (layer[k] for k in ("rows", "columns", "u", "tile"))
        events = [0] * inputs["pes_per_tile"]
        for col in range(0, cols, hardware.group_columns):
            pe = (col // hardware.group_columns) % inputs["pes_per_tile"]
            for _ in range(0, rows, inputs["rows_per_array"]):
                if occupancy[tile][pe] >= inputs["banks_per_pe"]:
                    raise ValueError("VGG16 placement exceeds the allocated PE banks")
                occupancy[tile][pe] += 1
                events[pe] += 1
        analog = analogue_cost(u, max(events), sum(events), hardware=hardware)
        digital = digital_cost(rows * cols, u, hardware=hardware)
        layers.append(dict(
            **layer, pe_events_per_vector=events,
            stage_s=max(events) * hardware.acim_event_s,
            analog_energy_j=analog.energy_j,
            digital_energy_j=digital.energy_j,
            digital_latency_s=digital.latency_s,
        ))

    groups = inputs["groups"]
    group_by_id = {g["id"]: g for g in groups}

    def request(selected):
        analog_layers = {i for gid in selected for i in group_by_id[gid]["layer_indices"]}
        energy = sum(r["analog_energy_j"] if i in analog_layers else r["digital_energy_j"]
                     for i, r in enumerate(layers))
        latency = 0.0
        for block in inputs["blocks"]:
            pos = 0
            while pos < len(block):
                index = block[pos]
                if index not in analog_layers:
                    latency += layers[index]["digital_latency_s"]
                    pos += 1
                    continue
                run = [index]
                pos += 1
                while pos < len(block) and block[pos] in analog_layers:
                    run.append(block[pos])
                    pos += 1
                if len({layers[i]["tile"] for i in run}) != len(run):
                    raise ValueError("Simultaneous pipeline stages must occupy distinct Tiles")
                if index >= 13:
                    latency += sum(layers[i]["stage_s"] for i in run)
                else:
                    side = math.isqrt(layers[index]["u"])
                    if side * side != layers[index]["u"]:
                        raise ValueError("Expected square feature maps")
                    latency += convolution_pipeline_completion(
                        side, side, [layers[i]["stage_s"] for i in run])
        return energy, latency

    e0, t0 = request(set())
    vector_counts = []
    for group in groups:
        counts = {layers[i]["u"] for i in group["layer_indices"]}
        if len(counts) != 1:
            raise ValueError("This VGG16 group profile requires one shared vector count")
        vector_counts.append(counts.pop())
    kappas = [g["kl_mean"] / u for g, u in zip(groups, vector_counts)]
    epsilon = regularizer(kappas)
    affinities = []
    for group, u, kappa in zip(groups, vector_counts, kappas):
        energy, latency = request({group["id"]})
        delta_e, delta_t = e0 - energy, t0 - latency
        benefit = normalized_benefit(delta_t, delta_e, t0, e0)
        risk = u * (kappa + epsilon)
        affinities.append(dict(group=group["id"], U=u, kappa=kappa, epsilon=epsilon,
                               kl_mean=group["kl_mean"], delta_energy_j=delta_e,
                               delta_latency_s=delta_t, normalized_benefit=benefit,
                               effective_risk=risk, affinity=affinity_score(benefit, risk)))
    ranked = [r["group"] for r in sorted(affinities, key=lambda x: (-x["affinity"], x["group"]))]
    accdrop = [g["id"] for g in sorted(groups, key=lambda x: (x["accuracy_drop_mean"], x["id"]))]
    prefixes = []
    for method, order in (("affinity", ranked), ("AccDrop", accdrop)):
        for k in range(len(order) + 1):
            chosen = sorted(order[:k])
            energy, latency = request(chosen)
            prefixes.append(dict(method=method, acim_group_count=k, acim_groups=chosen,
                                 energy_j=energy, latency_s=latency, edp_js=energy * latency))
    all_a_e, all_a_t = request(set(group_by_id))
    return dict(
        schema="hera.vgg16.results.v1", dcnm_peak_ops_s=hardware.dcnm_peak_ops_s,
        epsilon=epsilon, reference=dict(energy_j=e0, latency_s=t0, assignment="all_DCNM"),
        all_acim=dict(energy_j=all_a_e, latency_s=all_a_t),
        affinity_order=ranked, accdrop_order=accdrop, affinities=affinities, prefixes=prefixes,
        layers=layers, banks_per_pe=occupancy,
        scope="Fixed-size matrix workload with convolution-window pipeline dependencies.",
        accuracy_evaluation="Not evaluated; fixed group KL inputs.",
        capacity_scope="Digital-memory capacity is unconstrained in this mapping comparison.",
    )


def run(output_dir):
    result = calculate(json.loads((DATA / "inputs.json").read_text(encoding="utf-8")))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_bytes(
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    for name, rows in (("affinity.csv", result["affinities"]), ("mapping_prefixes.csv", result["prefixes"])):
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()} for row in rows)
    return {key: result[key] for key in ("dcnm_peak_ops_s", "epsilon", "reference", "all_acim", "affinity_order")}
