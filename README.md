<div align="center">

# ZQY Research Center · ML Systems Verification Harness

**Autonomous Long-Horizon Debugging, GPU-Memory Telemetry, and Deterministic Accept/Revert Gates for Vision Training Pipelines**

[![CI](https://github.com/Dapao7777/zqy-center-site/actions/workflows/ci.yml/badge.svg)](https://github.com/Dapao7777/zqy-center-site/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Telemetry-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-047857.svg)](LICENSE)
[![Portal](https://img.shields.io/badge/Portal-zqy.center-0f4c81)](https://zqy.center)

[Live Project Portal (zqy.center)](https://zqy.center) · [Verification Protocol](docs/verification-protocol.md) · [Allocator Telemetry Schema](docs/allocator-telemetry.md) · [DAS-PAC](https://github.com/Dapao7777/DAS-PAC)

</div>

---

## Overview

Single-step code patches frequently break downstream properties in GPU-memory-constrained computer-vision training stacks—where custom PyTorch autograd/rematerialization hooks, CUDA caching-allocator lifetime peaks, mixed-precision numerical drift, and frozen AP evaluation protocols interact across multiple files.

This repository hosts:
1. **A lightweight, deterministic verification harness (`harness/`)** providing environment fingerprinting, PyTorch allocated-peak vs. reserved-peak CUDA telemetry, and a strict CLI **ACCEPT / REVERT** gate runner.
2. **Protocol specifications (`docs/`)** defining how ordinary checkpoint savings and input rematerialization deltas are measured without conflation.
3. **The interactive project portal (`index.html`, served at [`https://zqy.center`](https://zqy.center))** showcasing the closed-loop engineering workflow and open research repositories.

---

## Closed-Loop Engineering Architecture

```mermaid
flowchart LR
    H["1. Hypothesize\nPinpoint VRAM / drift root"] --> P["2. Profile\nCUDA peak & step latency"]
    P --> E["3. Patch\nMulti-file autograd / loss"]
    E --> V["4. Verify Gates\nUnit + Seed42 + Frozen AP"]
    V -->|All gates pass| A["5. Accept\nRecord telemetry & export"]
    V -->|Unit / NaN / VRAM / AP fail| R["Auto-Revert & Trace\nEmit structured reasons"]
    R -.-> H
```

---

## Repository Structure

```text
.
├── harness/
│   ├── gate_runner.py         # Deterministic ACCEPT / REVERT CLI & gate evaluator
│   ├── memory_telemetry.py    # PyTorch allocated-peak vs. reserved-peak MiB profiler
│   └── seed_guard.py          # Seed42 determinism & runtime environment fingerprint
├── configs/
│   └── seed42_memory_gate.json # Reference gate thresholds & metric guard template
├── tests/
│   └── test_harness.py        # Automated unit & CLI exit-code regression suite
├── docs/
│   ├── verification-protocol.md
│   └── allocator-telemetry.md
├── .github/workflows/ci.yml   # GitHub Actions CI running unittest suite
├── index.html                 # Interactive web portal (https://zqy.center)
├── CNAME                      # Custom domain binding (zqy.center)
└── robots.txt                 # Search-engine indexing guard
```

---

## Quickstart

Zero third-party dependencies are required to run the gate evaluator and CPU regression suite (PyTorch/CUDA hooks activate automatically when `torch.cuda.is_available()` is true):

```bash
# 1. Run automated unit & CLI verification tests
python -m unittest discover -s tests -v

# 2. Evaluate a candidate run against frozen tolerances
python -m harness.gate_runner \
  --config configs/seed42_memory_gate.json \
  --measured path/to/measured_run.json \
  --seed 42
```

### Example Gate Verdict Output

```json
{
  "verdict": {
    "decision": "REVERT",
    "passed": false,
    "reasons": [
      "metric_regression: mAP50_continuous_pct dropped by 0.5000 (allowed <= 0.2000)"
    ],
    "metric_delta": -0.5,
    "vram_headroom_mib": 2140.0
  }
}
```

---

## Related Open Research Repositories

| Repository | Focus | Scope |
| --- | --- | --- |
| [**DAS-PAC**](https://github.com/Dapao7777/DAS-PAC) | Oriented Object Detection (`YOLO` / `RiO-DETRv2-N`) | Training-only decoder-aligned supervision, preprocessing-aware `uint8` input checkpointing, CUDA allocator telemetry, and HRSC/DOTA evaluators |
| [**HSI-Protocol-Audit**](https://github.com/Dapao7777/HSI-Protocol-Audit) | Hyperspectral Image Classification | Auditing evaluation protocol sensitivity and split leakage in patch-based benchmarks |
| [**CGMFNet**](https://github.com/Dapao7777/CGMFNet) | Computer Vision Architecture | Structured multi-scale feature fusion implementation |

---

## Contact

- **Maintainer**: Qiyun Zheng · ZQY Research Center
- **Portal**: https://zqy.center
- **Email**: `qiyun.zheng@zqy.center`
