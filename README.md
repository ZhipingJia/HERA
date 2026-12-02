# HERA

**A fully heterogeneous compute-in-memory memristor chip for flexible AI processing**

The associated manuscript is currently under review at *Science*.

HERA is a fully heterogeneous memristor compute-in-memory chip for flexible AI
processing. It integrates an Analogue CIM tier, a Digital Compute-Near-Memory
tier and a General-Purpose Compute tier to support different operator
granularities, arithmetic intensities and network structures.

HERA organizes these computing resources through **hybrid dataflow**, together
with **affinity-aware mapping** and **dynamic scheduling** to balance performance,
energy efficiency and inference accuracy.

This repository contains the HERA hardware model, core methods, and experiments
for Mask R-CNN and PrivateLoRA.

## Core methods

- **Affinity-aware mapping** considers performance and accuracy sensitivity when
  assigning computations to computing tiers. Cross-tier mapping preserves
  computing-tier choices for dynamic scheduling.
- **Dynamic scheduling** adapts computing-tier selection to changing computational
  demand, balancing performance and inference accuracy.

## Repository contents

| Module | Description |
|---|---|
| Hardware model | HERA hardware parameters and computation models |
| Affinity-aware mapping | Affinity-based mapping and a VGG16 example |
| Dynamic scheduling | Dynamic computing-tier selection |
| Mask R-CNN | Object detection and instance segmentation |
| PrivateLoRA | Cloud-edge collaborative language modelling |

## Getting started

Python 3.10 or later is required. Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Run the examples:

```bash
python -m hera all --output outputs
```

Replace `all` with `fig2`, `vgg16`, `mask-rcnn` or `privatelora` to run an individual example.

## Structure

```text
hera/
├── hardware.py        # Hardware model
├── affinity.py        # Affinity scores
├── scheduling.py      # Dynamic scheduling
├── experiments/       # Experiment examples
└── data/              # Supporting data

tests/                 # Tests
```
