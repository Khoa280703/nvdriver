#!/usr/bin/env python3
"""Test HBM gate preflight and restoration without touching a live GPU."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import hbm_gate


class HbmPrewriteTests(unittest.TestCase):
    def run_gate(self, samples, *, write_error=None, extra_args=()):
        with tempfile.TemporaryDirectory() as td:
            param = Path(td) / "ndiv"
            param.write_text("65\n")
            events = []

            def telemetry(_gpu):
                events.append("telemetry")
                return next(samples)

            def write(path, ndiv):
                self.assertEqual(path, param)
                events.append(ndiv)
                path.write_text(f"{ndiv}\n")
                if write_error and ndiv == 67:
                    raise write_error

            with (mock.patch.dict(hbm_gate.SYSFS_PARAM_BY_ARCH, {"ga100": param}),
                  mock.patch.object(hbm_gate, "resolve_live_nvidia_smi_id", return_value="0"),
                  mock.patch.object(hbm_gate, "sysfs_param_lock", side_effect=lambda *a, **kw: contextlib.nullcontext()),
                  mock.patch.object(hbm_gate, "query_ecc_and_temp_nvidia_smi", side_effect=telemetry),
                  mock.patch.object(hbm_gate, "write_sysfs_ndiv", side_effect=write),
                  mock.patch.object(hbm_gate, "run_cuda_sweep_subprocess", side_effect=AssertionError("unexpected sweep")),
                  mock.patch.object(hbm_gate.time, "sleep"),
                  contextlib.redirect_stdout(io.StringIO()) as stdout,
                  contextlib.redirect_stderr(io.StringIO()) as stderr):
                rc = hbm_gate.main(["--arch", "ga100", "--ndiv", "67", *extra_args])
            self.assertEqual(param.read_text(), "65\n")
            return rc, events, stdout.getvalue(), stderr.getvalue()

    def test_unsafe_prewrite_sample_never_writes_or_restores(self):
        baseline = hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=50, mem_clock_mhz=1755)
        for sample, verdict in (
            (hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=90, mem_clock_mhz=1755),
             "FAIL_THERMAL"),
            (hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=50, mem_temp_c=90, mem_clock_mhz=1755),
             "FAIL_THERMAL"),
            (hbm_gate.EccSample(available=False), "FAIL_TELEMETRY_UNAVAILABLE"),
        ):
            with self.subTest(sample=sample):
                rc, events, stdout, _ = self.run_gate(iter([baseline, sample, sample, baseline]))
                self.assertEqual(rc, 1)
                self.assertEqual(events, ["telemetry", "telemetry"])
                report = json.loads(stdout)
                self.assertEqual(report["history"][0]["verdict"], verdict)
                self.assertIsNone(report["restore_ok"])

    def test_read_only_probe_does_not_report_restoration(self):
        hot = hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=90, mem_clock_mhz=1755)
        rc, events, stdout, _ = self.run_gate(iter([hot]), extra_args=("--no-sysfs",))
        self.assertEqual(rc, 1)
        self.assertEqual(events, ["telemetry"])
        self.assertIsNone(json.loads(stdout)["restore_ok"])

    def test_baseline_clock_is_required_before_trying_a_rung(self):
        baseline = hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=50)
        rc, events, _, stderr = self.run_gate(iter([baseline] * 6))
        self.assertEqual(rc, 2)
        self.assertEqual(events, ["telemetry"])
        self.assertIn("cannot verify NDIV restoration", stderr)

    def test_failed_write_is_still_followed_by_restore(self):
        baseline = hbm_gate.EccSample(sec_total=0, ded_total=0, gpu_temp_c=50, mem_clock_mhz=1755)
        rc, events, stdout, stderr = self.run_gate(iter([baseline] * 3), write_error=OSError("write failed"))
        self.assertEqual(rc, 1)
        self.assertEqual(events, ["telemetry", "telemetry", 67, 65, "telemetry"])
        self.assertIs(json.loads(stdout)["restore_ok"], True)
        self.assertIn("write failed", stderr)


if __name__ == "__main__":
    unittest.main()
