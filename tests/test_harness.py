"""Unit tests for the ML Systems verification gate and telemetry helpers."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from harness.gate_runner import GateConfig, GateMetrics, evaluate_gate
from harness.memory_telemetry import collect_memory_snapshot
from harness.seed_guard import apply_deterministic_seed, capture_environment


class TestVerificationHarness(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GateConfig(
            baseline_metric_name="mAP50_continuous_pct",
            baseline_metric_value=80.0,
            max_metric_drop=0.20,
            max_allocated_peak_mib=10240.0,
            min_throughput_ratio=0.92,
        )

    def test_accepts_clean_memory_improvement(self) -> None:
        measured = GateMetrics(
            unit_tests_passed=True,
            nan_detected=False,
            allocated_peak_mib=8640.0,
            metric_value=80.15,
            throughput_ratio=0.97,
        )
        verdict = evaluate_gate(self.cfg, measured)
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.decision, "ACCEPT")
        self.assertEqual(verdict.reasons, [])
        self.assertGreater(verdict.vram_headroom_mib, 0.0)

    def test_reverts_on_silent_metric_regression(self) -> None:
        measured = GateMetrics(
            unit_tests_passed=True,
            nan_detected=False,
            allocated_peak_mib=8100.0,
            metric_value=79.50,
            throughput_ratio=0.99,
        )
        verdict = evaluate_gate(self.cfg, measured)
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.decision, "REVERT")
        self.assertTrue(any("metric_regression" in r for r in verdict.reasons))

    def test_reverts_on_vram_spike_and_nan(self) -> None:
        measured = GateMetrics(
            unit_tests_passed=True,
            nan_detected=True,
            allocated_peak_mib=11800.0,
            metric_value=80.0,
            throughput_ratio=0.85,
        )
        verdict = evaluate_gate(self.cfg, measured)
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.decision, "REVERT")
        self.assertEqual(len(verdict.reasons), 3)

    def test_reverts_on_failed_unit_checks(self) -> None:
        measured = GateMetrics(
            unit_tests_passed=False,
            nan_detected=False,
            allocated_peak_mib=8000.0,
            metric_value=80.5,
            throughput_ratio=1.0,
        )
        verdict = evaluate_gate(self.cfg, measured)
        self.assertFalse(verdict.passed)
        self.assertTrue(any("unit_tests_failed" in r for r in verdict.reasons))

    def test_environment_and_memory_snapshot_schema(self) -> None:
        apply_deterministic_seed(42)
        env = capture_environment(seed=42).to_dict()
        self.assertEqual(env["seed"], 42)
        self.assertIn("python_version", env)
        snap = collect_memory_snapshot(label="unit_test").to_dict()
        self.assertEqual(snap["label"], "unit_test")
        self.assertIn("allocated_peak_mib", snap)
        self.assertIn("reserved_peak_mib", snap)

    def test_cli_runner_exit_codes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            ok_path = Path(tmp) / "ok.json"
            bad_path = Path(tmp) / "bad.json"
            cfg_path.write_text(json.dumps(self.cfg.__dict__), encoding="utf-8")
            ok_path.write_text(
                json.dumps(
                    {
                        "unit_tests_passed": True,
                        "nan_detected": False,
                        "allocated_peak_mib": 9000.0,
                        "metric_value": 80.1,
                        "throughput_ratio": 0.96,
                    }
                ),
                encoding="utf-8",
            )
            bad_path.write_text(
                json.dumps(
                    {
                        "unit_tests_passed": True,
                        "nan_detected": False,
                        "allocated_peak_mib": 14000.0,
                        "metric_value": 80.1,
                        "throughput_ratio": 0.96,
                    }
                ),
                encoding="utf-8",
            )
            res_ok = subprocess.run(
                [sys.executable, "-m", "harness.gate_runner", "--config", str(cfg_path), "--measured", str(ok_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0)
            self.assertEqual(json.loads(res_ok.stdout)["verdict"]["decision"], "ACCEPT")

            res_bad = subprocess.run(
                [sys.executable, "-m", "harness.gate_runner", "--config", str(cfg_path), "--measured", str(bad_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1)
            self.assertEqual(json.loads(res_bad.stdout)["verdict"]["decision"], "REVERT")


if __name__ == "__main__":
    unittest.main()
