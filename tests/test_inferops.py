import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from inferops import client, engine, service
from inferops.cli import main
from inferops.config import Config, initialize, key_path, load_config, read_key, read_profile


class ConfigTests(unittest.TestCase):
    def test_qwen4_profile(self):
        cfg = read_profile("qwen4")
        self.assertEqual(cfg.model.id, "Qwen/Qwen4-35B-A3B-FP8")
        self.assertTrue(cfg.model.nightly)
        self.assertEqual(cfg.engine.gpu_memory_utilization, .75)
        self.assertEqual(cfg.server.host, "127.0.0.1")

    def test_qwen3_profile(self):
        cfg = read_profile("qwen3")
        self.assertFalse(cfg.model.nightly)
        self.assertEqual(cfg.model.served_name, "qwen3")

    def test_config_and_key_are_private_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            initialize(path, "qwen4", lan=True)
            self.assertEqual(load_config(path).server.host, "0.0.0.0")
            key = read_key(path)
            self.assertEqual(len(key), 64)
            for p in (path, key_path(path)):
                self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(ValueError):
                initialize(path, "qwen3")
            self.assertEqual(read_key(path), key)
            self.assertNotIn(key, path.read_text())

    def test_insecure_key_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            initialize(path, "qwen4")
            key_path(path).chmod(0o644)
            with self.assertRaises(ValueError):
                read_key(path)

    def test_invalid_config_rejected(self):
        data = read_profile("qwen4").model_dump()
        data["engine"]["gpu_memory_utilization"] = 1.1
        with self.assertRaises(ValueError):
            Config.model_validate(data)
        data = read_profile("qwen4").model_dump()
        data["engine"]["unknown"] = True
        with self.assertRaises(ValueError):
            Config.model_validate(data)

    def test_symlink_key_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            initialize(path, "qwen4")
            secret = key_path(path)
            moved = secret.with_name("other-key")
            secret.rename(moved)
            secret.symlink_to(moved)
            with self.assertRaises(OSError):
                read_key(path)


class EngineTests(unittest.TestCase):
    def test_expected_command(self):
        cfg = read_profile("qwen4")
        args = engine.serve_args(cfg)
        self.assertEqual(args[:3], ["vllm", "serve", cfg.model.id])
        for option in ("--language-model-only", "--trust-remote-code",
                       "--enable-auto-tool-choice", "--attention-config.indexer_kv_dtype"):
            self.assertIn(option, args)
        self.assertNotIn("--api-key", args)
        self.assertNotIn("--speculative-config", args)
        cfg.engine.mtp_tokens = 3
        args = engine.serve_args(cfg)
        self.assertEqual(json.loads(args[args.index("--speculative-config") + 1])["method"], "mtp")

    def test_revision_passed(self):
        cfg = read_profile("qwen4")
        cfg.model.revision = "abc123"
        args = engine.serve_args(cfg)
        self.assertEqual(args[args.index("--revision") + 1], "abc123")

    def test_runtime_key_not_in_argv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            cfg = initialize(path, "qwen4")
            key = read_key(path)
            self.assertEqual(engine.runtime_env(cfg, path)["VLLM_API_KEY"], key)
            self.assertNotIn(key, engine.serve_args(cfg))

    def test_nightly_install_command(self):
        with patch("inferops.engine.shutil.which", return_value="/bin/sh"):
            args = engine.install_command(read_profile("qwen4"))
        self.assertIn("https://wheels.vllm.ai/nightly", args)
        self.assertIn("vllm>=0.36.0.dev0", args)
        self.assertIn("--prerelease", args)

    def test_version_gate(self):
        with patch("inferops.engine.importlib.metadata.version", return_value="0.35.0"):
            with self.assertRaises(ValueError):
                engine.check_version(read_profile("qwen4"))
        with patch("inferops.engine.importlib.metadata.version", return_value="0.36.0.dev1"):
            self.assertEqual(engine.check_version(read_profile("qwen4")), "0.36.0.dev1")


class ServiceTests(unittest.TestCase):
    def test_systemd_unit(self):
        result = service.render_unit(Path("/home/a b/%x/config.yaml"), "/home/a b/.venv/bin/python")
        self.assertIn('"/home/a b/%%x/config.yaml"', result)
        self.assertIn("Restart=on-failure", result)
        self.assertNotIn("VLLM_API_KEY", result)
        self.assertIn("WantedBy=default.target", result)

    def test_existing_conflicting_service_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp, patch("inferops.service.ctl") as ctl:
            unit = Path(temp) / "inferops.service"
            unit.write_text("original")
            with patch("inferops.service.unit_path", return_value=unit):
                with self.assertRaises(ValueError):
                    service.install_unit(Path(temp) / "config.yaml")
            self.assertEqual(unit.read_text(), "original")
            ctl.assert_not_called()

    def test_start_restarts_when_requested(self):
        with patch("inferops.service.install_unit"), patch("inferops.service.ctl") as ctl:
            service.start(Path("/tmp/config.yaml"), restart=True)
            ctl.assert_called_once_with("restart", service.UNIT)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            return
        if self.headers.get("Authorization") != "Bearer test-key":
            self.send_error(401)
            return
        data = json.dumps({"data": [{"id": "qwen4"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer test-key":
            self.send_error(401)
            return
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in [
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {"content": " world"}}]},
                {"choices": [], "usage": {"completion_tokens": 2}},
            ]:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.config = read_profile("qwen4")
        cls.config.server.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_authenticated_readiness(self):
        self.assertTrue(client.readiness(self.config, "test-key")[0])
        self.assertFalse(client.readiness(self.config, "bad-key")[0])

    def test_model_alias_mismatch(self):
        cfg = self.config.model_copy(deep=True)
        cfg.model.served_name = "wrong"
        self.assertFalse(client.readiness(cfg, "test-key")[0])

    def test_streaming_benchmark(self):
        result = client.benchmark(self.config, "test-key", "hello", 16, 2, 0)
        self.assertEqual(result["mean"]["completion_tokens"], 2)
        self.assertGreater(result["mean"]["output_tokens_per_s"], 0)
        self.assertIsNotNone(result["mean"]["ttft_s"])
        self.assertEqual(len(result["samples"]), 2)


class CLITests(unittest.TestCase):
    def test_init_and_command(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()) as output:
            path = str(Path(temp) / "config.yaml")
            self.assertEqual(main(["--config", path, "init"]), 0)
            self.assertEqual(main(["--config", path, "command"]), 0)
            self.assertIn("vllm serve Qwen/Qwen4-35B-A3B-FP8", output.getvalue())
            self.assertNotIn(read_key(Path(path)), output.getvalue())


if __name__ == "__main__":
    unittest.main()
