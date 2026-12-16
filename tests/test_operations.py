"""Offline regression tests for boot, model profiles and operational reporting."""
import contextlib
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from inferops import client, engine, metrics, service
from inferops.cli import main
from inferops.config import Config, initialize, load_config, read_key, read_profile


class StartupTests(unittest.TestCase):
    def test_startup_distinguishes_login_boot_and_disabled(self):
        with patch("inferops.service.ctl") as ctl, patch("inferops.service.linger_state") as linger:
            ctl.return_value.stdout = "enabled\n"
            linger.return_value = "no"
            self.assertIn("login only", service.startup_status())
            linger.return_value = "yes"
            self.assertIn("boot", service.startup_status())
            ctl.return_value.stdout = "disabled\n"
            self.assertIn("disabled", service.startup_status())

    def test_boot_is_idempotent_and_targets_current_user(self):
        with (patch("inferops.service.linger_state", side_effect=["no", "yes", "yes"]),
              patch("subprocess.run") as run):
            run.return_value.returncode = 0
            service.enable_boot()
            service.enable_boot()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0],
                             ["loginctl", "--no-ask-password", "enable-linger", str(os.getuid())])

    def test_boot_does_not_claim_success_if_lingering_is_off(self):
        with (patch("inferops.service.linger_state", return_value="no"),
              patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)),
              self.assertRaisesRegex(ValueError, "unconfirmed")):
            service.enable_boot()

    def test_missing_loginctl_does_not_block_status(self):
        with patch("subprocess.run", side_effect=FileNotFoundError()):
            self.assertEqual(service.linger_state(), "unknown")

    def test_boot_path_includes_cuda_without_login_environment(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            cfg = initialize(path, "qwen4")
            cuda = Path(root) / "bin"
            cuda.mkdir()
            (cuda / "nvcc").touch()
            with patch.dict(os.environ, {"PATH": "/nonexistent", "CUDA_HOME": root}, clear=True):
                env = engine.runtime_env(cfg, path)
            self.assertIn(str(cuda), env["PATH"].split(os.pathsep))


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "config.yaml"
        self.cfg = initialize(self.path, "qwen4", lan=True)
        self.cli = ["--config", str(self.path)]

    def test_pins_are_used_by_install_and_run(self):
        self.cfg.model.vllm_version = "0.36.0rc1.dev172+ga565e2555"
        self.cfg.model.nightly_commit = "a" * 40
        with patch("inferops.engine.shutil.which", return_value="/bin/sh"):
            args = engine.install_command(self.cfg, upgrade=True)
        self.assertIn("vllm==" + self.cfg.model.vllm_version, args)
        self.assertIn("https://wheels.vllm.ai/" + "a" * 40, args)
        with (patch("importlib.metadata.version", return_value="0.36.1"),
              self.assertRaisesRegex(ValueError, "pinned")):
            engine.check_version(self.cfg)

    def test_invalid_pins_are_rejected(self):
        for updates in ({"vllm_version": "0.1"}, {"vllm_version": ">=1"},
                        {"nightly_commit": "latest"}, {"nightly_commit": "a" * 40, "nightly": False}):
            data = self.cfg.model_dump()
            data["model"].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                Config.model_validate(data)

    def test_switch_is_reversible_and_preserves_network_and_key(self):
        key = read_key(self.path)
        before = self.path.read_bytes()
        with (patch("inferops.service.state", return_value="inactive"),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(main(self.cli + ["switch", "qwen3"]), 0)
            cfg = load_config(self.path)
            self.assertEqual(cfg.model.served_name, "qwen3")
            self.assertEqual(cfg.server, self.cfg.server)
            backup, = self.path.parent.glob("config.qwen4.*.yaml")
            self.assertEqual(backup.read_bytes(), before)
            for file in (self.path, backup):
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(main(self.cli + ["switch", str(backup)]), 0)
        self.assertEqual(load_config(self.path), self.cfg)
        self.assertEqual(read_key(self.path), key)

    def test_live_switch_blocked_and_preview_has_no_side_effects(self):
        before = self.path.read_bytes()
        with (patch("inferops.service.state", return_value="active"),
              contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(main(self.cli + ["switch", "qwen3", "--dry-run"]), 0)
            self.assertIn("Qwen3-8B", output.getvalue())
            self.assertNotIn(read_key(self.path), output.getvalue())
            self.assertEqual(main(self.cli + ["switch", "qwen3"]), 1)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.glob("*.yaml")), [self.path])

    def test_test_command_rejects_empty_or_wrong_model(self):
        for model, answer in (("qwen3", "ok"), ("qwen4", "")):
            body = {"model": model, "choices": [{"message": {"content": answer}}]}
            with (patch("inferops.client.request", return_value=io.BytesIO(json.dumps(body).encode())),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                self.assertEqual(main(self.cli + ["test"]), 1)


class MetricsTests(unittest.TestCase):
    def test_model_filter_and_weighted_metrics(self):
        text = """
vllm:num_requests_running{engine="0",model_name="qwen4"} 1
vllm:num_requests_running{engine="1",model_name="qwen4"} 2
vllm:num_requests_running{model_name="other"} 99
vllm:kv_cache_usage_perc{engine="0"} 0.12
vllm:kv_cache_usage_perc{engine="1"} 0.35
vllm:prefix_cache_hits_total 1e2
vllm:prefix_cache_queries_total 400
vllm:request_success_total{finished_reason="stop"} 6
vllm:request_success_total{finished_reason="error"} 1
vllm:request_queue_time_seconds_sum{engine="0"} 0.12
vllm:request_queue_time_seconds_sum{engine="1"} 0.2
vllm:request_queue_time_seconds_count{engine="0"} 3
vllm:request_queue_time_seconds_count{engine="1"} 5
"""
        data = metrics.summarize(text, "qwen4")
        self.assertEqual(data["running"], 3)
        self.assertEqual(data["max_kv_cache_used_pct"], 35)
        self.assertEqual(data["prefix_cache_hit_pct"], 25)
        self.assertEqual(data["mean_queue_ms"], 40)
        self.assertEqual(data["finished_by_reason"], {"stop": 6, "error": 1})

    def test_missing_or_zero_samples_do_not_imply_zero_latency(self):
        text = "vllm:num_requests_running 0\nvllm:prefix_cache_queries_total 0\n"
        data = metrics.summarize(text, "qwen4")
        self.assertEqual(data["running"], 0)
        self.assertIsNone(data["prefix_cache_hit_pct"])
        self.assertIsNone(data["mean_ttft_ms"])
        with self.assertRaisesRegex(ValueError, "No recognized"):
            metrics.summarize('vllm:prompt_tokens_total{model_name="other"} 40', "qwen4")


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_profile("qwen4")

    def test_requests_overlap_and_totals_exclude_warmup(self):
        barrier = threading.Barrier(2, timeout=3)

        def sample(*args):
            if threading.current_thread() is threading.main_thread():
                return {"completion_tokens": 999}
            barrier.wait()
            return {"completion_tokens": 8}

        with patch("inferops.client.benchmark_once", side_effect=sample):
            result = client.benchmark(self.cfg, "key", "test", 8, 4, concurrency=2)
        self.assertFalse(result["sequential"])
        self.assertEqual(result["succeeded"], 4)
        self.assertAlmostEqual(result["aggregate_output_tokens_per_s"] * result["elapsed_s"], 32)

    def test_percentiles_and_errors(self):
        rows = [{"completion_tokens": i, "ttft_s": i / 10, "estimated_tpot_s": None}
                for i in range(1, 21)]
        with patch("inferops.client.benchmark_once", side_effect=[*rows, TimeoutError("timeout")]):
            result = client.benchmark(self.cfg, "key", "test", 32, 21, warmup=0)
        self.assertEqual(result["p50"]["ttft_s"], 1.0)
        self.assertEqual(result["p95"]["ttft_s"], 1.9)
        self.assertIsNone(result["mean"]["estimated_tpot_s"])
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["errors"], [{"request": 21, "error": "timeout"}])

    def test_stream_errors_and_missing_done(self):
        for raw in (b'data: {"error":"ignored"}\n', b'data: {"choices":[]}\n',
                    b'data: {"choices":[]}\ndata: [DONE]\n', b'data: {"choices":null}\n'):
            with patch("inferops.client.request", return_value=io.BytesIO(raw)):
                result = client.benchmark(self.cfg, "key", "test", 8, 1, warmup=0)
            self.assertEqual(result["failed"], 1)
            self.assertEqual(result["aggregate_output_tokens_per_s"], 0)
            self.assertNotIn("ignored", json.dumps(result))

    def test_invalid_concurrency_rejected_before_warmup(self):
        with patch("inferops.client.benchmark_once") as sample:
            with self.assertRaises(ValueError):
                client.benchmark(self.cfg, "key", "test", 8, 1, concurrency=2)
            sample.assert_not_called()
