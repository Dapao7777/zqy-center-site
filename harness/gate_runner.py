"""Closed-loop accept/revert verification gate for ML systems patches."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .seed_guard import capture_environment


@dataclass(frozen=True)
class GateConfig:
    """Hard verification tolerances for a candidate patch."""

    baseline_metric_name: str
    baseline_metric_value: float
    max_metric_drop: float
    max_allocated_peak_mib: float
    min_throughput_ratio: float = 0.90
    require_unit_tests: bool = True
    require_zero_nan: bool = True


@dataclass(frozen=True)
class GateMetrics:
    """Measured outputs from running a candidate patch through the harness."""

    unit_tests_passed: bool
    nan_detected: bool
    allocated_peak_mib: float
    metric_value: float
    throughput_ratio: float = 1.0
    notes: Optional[str] = None


@dataclass(frozen=True)
class GateVerdict:
    """Structured accept/revert decision emitted for agentic loops."""

    decision: str  # "ACCEPT" or "REVERT"
    passed: bool
    reasons: List[str] = field(default_factory=list)
    metric_delta: float = 0.0
    vram_headroom_mib: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_gate(config: GateConfig, measured: GateMetrics) -> GateVerdict:
    """Evaluate a candidate patch against frozen correctness, VRAM, and metric gates."""
    reasons: List[str] = []

    if config.require_unit_tests and not measured.unit_tests_passed:
        reasons.append("unit_tests_failed: CPU geometry/replay checks did not pass")

    if config.require_zero_nan and measured.nan_detected:
        reasons.append("numerical_drift: NaN or Inf encountered during forward/backward")

    vram_headroom = round(config.max_allocated_peak_mib - measured.allocated_peak_mib, 2)
    if measured.allocated_peak_mib > config.max_allocated_peak_mib:
        reasons.append(
            f"vram_budget_exceeded: {measured.allocated_peak_mib:.2f} MiB > "
            f"{config.max_allocated_peak_mib:.2f} MiB limit"
        )

    metric_delta = round(measured.metric_value - config.baseline_metric_value, 4)
    if metric_delta < -abs(config.max_metric_drop):
        reasons.append(
            f"metric_regression: {config.baseline_metric_name} dropped by "
            f"{abs(metric_delta):.4f} (allowed <= {config.max_metric_drop:.4f})"
        )

    if measured.throughput_ratio < config.min_throughput_ratio:
        reasons.append(
            f"throughput_regression: ratio {measured.throughput_ratio:.3f} < "
            f"{config.min_throughput_ratio:.3f}"
        )

    passed = len(reasons) == 0
    return GateVerdict(
        decision="ACCEPT" if passed else "REVERT",
        passed=passed,
        reasons=reasons,
        metric_delta=metric_delta,
        vram_headroom_mib=vram_headroom,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic accept/revert verification gate on candidate metrics."
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to gate config JSON")
    parser.add_argument("--measured", required=True, type=Path, help="Path to measured run JSON")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed tag")
    args = parser.parse_args()

    cfg_data = json.loads(args.config.read_text(encoding="utf-8"))
    meas_data = json.loads(args.measured.read_text(encoding="utf-8"))

    verdict = evaluate_gate(GateConfig(**cfg_data), GateMetrics(**meas_data))
    payload = {
        "environment": capture_environment(seed=args.seed).to_dict(),
        "verdict": verdict.to_dict(),
    }
    print(json.dumps(payload, indent=2))
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
