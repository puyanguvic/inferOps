"""Exercise the shell bootstrap with a real venv and an offline mock uv."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[1] / "scripts" / "install.sh"


@unittest.skipIf(os.geteuid() == 0, "installer deliberately refuses root")
class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "project with spaces"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copyfile(INSTALLER, self.root / "scripts" / "install.sh")
        self.target = self.root / ".venv"
        home = Path(self.tmp.name) / "home"
        home.mkdir()
        bin_dir = Path(self.tmp.name) / "bin"
        bin_dir.mkdir()
        self.log = Path(self.tmp.name) / "uv.jsonl"
        mock_uv = bin_dir / "uv"
        mock_uv.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys, venv\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['TEST_UV_LOG'], 'a') as out:\n"
            "    out.write(json.dumps({'args': args, 'venv': os.environ.get('VIRTUAL_ENV')}) + '\\n')\n"
            "if args[0] == 'venv':\n"
            # Match uv on Linux. A copied relocatable Python can lose its standard library.
            "    venv.EnvBuilder(with_pip=False, symlinks=True).create(args[1])\n"
            "elif args[:2] == ['pip', 'install']:\n"
            "    target = pathlib.Path(args[args.index('--python') + 1])\n"
            "    cli = target.with_name('inferops')\n"
            "    cli.write_text('#!/bin/sh\\nexit 0\\n')\n"
            "    cli.chmod(0o755)\n"
            "else:\n"
            "    sys.exit('unexpected uv invocation')\n"
        )
        mock_uv.chmod(0o755)
        self.env = os.environ.copy()
        for var in ("VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "PYTHONHOME", "PYTHONPATH",
                    "_OLD_VIRTUAL_PATH", "_OLD_VIRTUAL_PYTHONHOME"):
            self.env.pop(var, None)
        self.env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
                        TEST_UV_LOG=str(self.log),
                        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])

    def run_install(self):
        return subprocess.run(
            ["bash", str(self.root / "scripts" / "install.sh"), "--manager-only"],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=60, check=False,
        )

    def commands(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_existing_environment_is_activated_and_preserved(self):
        venv.EnvBuilder(with_pip=False, symlinks=True).create(self.target)
        marker = self.target / "preserve-me"
        marker.write_text("existing package data")

        result = self.run_install()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reusing existing virtual environment", result.stdout)
        commands = self.commands()
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]["args"][:2], ["pip", "install"])
        self.assertEqual(Path(commands[0]["venv"]).resolve(), self.target.resolve())
        self.assertEqual(marker.read_text(), "existing package data")

    def test_missing_environment_is_created_then_activated(self):
        result = self.run_install()

        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.commands()
        self.assertEqual(commands[0]["args"][0], "venv")
        self.assertEqual(commands[1]["args"][:2], ["pip", "install"])
        self.assertEqual(Path(commands[1]["venv"]).resolve(), self.target.resolve())

    def test_incomplete_environment_is_not_overwritten(self):
        self.target.mkdir()
        marker = self.target / "preserve-me"
        marker.write_text("existing data")

        result = self.run_install()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Existing environment is incomplete", result.stderr)
        self.assertEqual(marker.read_text(), "existing data")
        self.assertFalse(self.log.exists())

    def test_moved_environment_is_not_used(self):
        old = self.root / "old-venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(old)
        old.rename(self.target)
        result = self.run_install()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot activate the existing virtual environment", result.stderr)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
