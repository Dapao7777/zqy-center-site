# Closed-Loop Verification Protocol

This document specifies the accept/revert gating contract used when evaluating automated or human-authored ML systems patches across GPU-memory-constrained vision pipelines.

## 1. Execution Stages

Every candidate patch passes through five deterministic stages:

1. **Hypothesize** — Identify a concrete VRAM peak, numerical drift, or throughput bottleneck across autograd hooks, checkpoint boundaries, loss heads, or data pipelines.
2. **Profile** — Measure baseline PyTorch `allocated_peak_mib` separately from caching-allocator `reserved_peak_mib` (`harness/memory_telemetry.py`).
3. **Patch** — Apply minimal multi-file changes without breaking wrapper-free deployment export (`export.py`).
4. **Verify Gates** — Run CPU geometry/replay unit tests, deterministic `seed42` short/formal checks, and frozen metric evaluators (e.g., continuous AP rather than VOC07 approximations).
5. **Accept or Revert** — `harness/gate_runner.py` exits `0` (`ACCEPT`) only when every gate passes; any unit failure, NaN/Inf, VRAM budget violation, throughput drop, or metric regression exits `1` (`REVERT`) with machine-readable reasons.

## 2. Separation of Memory Deltas

When auditing checkpointing and preprocessing-aware input rematerialization (as in [`DAS-PAC`](https://github.com/Dapao7777/DAS-PAC)):

- Always record **ordinary checkpoint savings** and **input rematerialization deltas** as distinct measurements.
- Never conflate PyTorch `max_memory_allocated` with `max_memory_reserved` or `nvidia-smi` process totals.
- Do not extrapolate cross-platform (Windows vs. Linux) memory parity without explicit measurements on each target OS.
