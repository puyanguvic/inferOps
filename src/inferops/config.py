"""Validated profiles and private local configuration."""
from __future__ import annotations

import os
import re
import secrets
import stat
import tempfile
import time
from importlib.resources import files
from pathlib import Path
from typing import Literal

import yaml
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROFILES = ("qwen4", "qwen3")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Model(StrictModel):
    id: str = Field(min_length=1)
    served_name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    revision: str | None = None
    minimum_vllm: str
    vllm_version: str | None = None
    nightly: bool = False
    nightly_commit: str | None = Field(default=None, pattern="^[0-9a-f]{40}$")
    trust_remote_code: bool = False
    reasoning_parser: str | None = None
    tool_call_parser: str | None = None

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if value.startswith("-") or any(ord(c) < 32 for c in value):
            raise ValueError("invalid model ID/path")
        return value

    @field_validator("minimum_vllm")
    @classmethod
    def valid_version(cls, value: str) -> str:
        Version(value)
        return value

    @model_validator(mode="after")
    def check_pin(self) -> Model:
        if self.vllm_version is not None and Version(self.vllm_version) < Version(self.minimum_vllm):
            raise ValueError("vllm_version must satisfy minimum_vllm")
        if self.nightly_commit and not self.nightly:
            raise ValueError("nightly_commit requires nightly: true")
        return self


class Engine(StrictModel):
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    tensor_parallel_size: int = Field(default=1, ge=1)
    gpu_memory_utilization: float = Field(default=0.75, gt=0, le=0.95)
    max_model_len: int = Field(default=32768, ge=128)
    max_num_seqs: int = Field(default=4, ge=1)
    prefix_caching: bool = True
    language_model_only: bool = False
    kv_cache_dtype: Literal["auto", "fp8", "nvfp4"] = "auto"
    indexer_kv_dtype: Literal["fp8"] | None = None
    disable_flashinfer_autotune: bool = False
    mtp_tokens: int = Field(default=0, ge=0, le=3)


class Server(StrictModel):
    host: Literal["127.0.0.1", "0.0.0.0"] = "127.0.0.1"
    port: int = Field(default=18000, ge=1024, le=65535)
    readiness_timeout: int = Field(default=3600, ge=30, le=14400)


class Config(StrictModel):
    model: Model
    engine: Engine
    server: Server

    @model_validator(mode="after")
    def check_model_options(self) -> Config:
        if self.engine.mtp_tokens and self.model.reasoning_parser != "qwen4":
            raise ValueError("this release supports MTP tuning only for qwen4")
        return self

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}"


def default_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "inferops" / "config.yaml"


def load_config(path: Path) -> Config:
    try:
        return Config.model_validate(yaml.safe_load(path.read_text()))
    except FileNotFoundError:
        raise ValueError(f"No configuration at {path}; run inferops init first") from None


def read_profile(name: str) -> Config:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; choose from {', '.join(PROFILES)}")
    return Config.model_validate(yaml.safe_load(
        files("inferops").joinpath("profiles", name + ".yaml").read_text()
    ))


def key_path(path: Path) -> Path:
    return path.parent / "api-key"


def create_private(path: Path, content: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(content)


def ensure_key(path: Path) -> None:
    try:
        create_private(key_path(path), secrets.token_hex(32) + "\n")
    except FileExistsError:
        pass
    read_key(path)


def read_key(path: Path) -> str:
    target = key_path(path)
    # Refuse symlinks, nonregular files and group/other permissions.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK
    try:
        fd = os.open(target, flags)
    except FileNotFoundError:
        raise ValueError(f"API key missing at {target}; run inferops init") from None
    with os.fdopen(fd, "r") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f"API key must be an owner-only regular file: {target}")
        key = source.read(1024).strip()
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("API key must be a 64-character lowercase hex string")
    return key


def initialize(path: Path, profile: str, lan: bool = False) -> Config:
    if path.exists():
        raise ValueError(f"Configuration already exists: {path}; edit it without overwriting")
    config = read_profile(profile)
    if lan:
        config.server.host = "0.0.0.0"
    # Persist the key first so a configuration is never created without one.
    ensure_key(path)
    create_private(path, yaml.safe_dump(config.model_dump(), sort_keys=False))
    return config


def switch_target(current: Config, source: str) -> Config:
    """Apply a model and its engine settings without changing the listening address."""
    if source in PROFILES:
        target = read_profile(source)
        if target.model.id == current.model.id:
            raise ValueError(f"{source} is already selected. Keeping the existing settings.")
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise ValueError(f"Expected a profile ({', '.join(PROFILES)}) or an existing YAML file")
        target = load_config(path)
    target.server = current.server
    return target


def replace_config(path: Path, current: Config, target: Config) -> Path:
    """Keep a private copy for rollback and atomically replace the active YAML."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Switch requires a regular configuration file")
    original = path.read_text()
    if Config.model_validate(yaml.safe_load(original)) != current:
        raise ValueError("Configuration changed during switch. Retry with the latest configuration.")
    backup = path.with_name(f"{path.stem}.{current.model.served_name}.{time.time_ns()}.yaml")
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        candidate = Path(work) / "new.yaml"
        create_private(candidate, yaml.safe_dump(target.model_dump(), sort_keys=False))
        create_private(backup, original)
        candidate.replace(path)
    return backup
