"""Configuration and profile loading for spark-ctl."""

from __future__ import annotations

import os
import socket
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "spark-ctl" / "cluster.env"
USER_PROFILES_DIR = Path.home() / ".config" / "spark-ctl" / "profiles"


@dataclass(frozen=True)
class ClusterConfig:
    head_host: str = "spark-head"
    worker_host: str = "spark-worker"
    head_roce_ip: str = "198.51.100.11"
    worker_roce_ip: str = "198.51.100.12"
    head_socket_ifname: str = "enp1s0f0np0"
    worker_socket_ifname: str = "enp1s0f1np1"
    head_ib_hca: str = "rocep1s0f0,roceP2p1s0f0"
    worker_ib_hca: str = "rocep1s0f1,roceP2p1s0f1"
    master_port: int = 29501
    vllm_port: int = 8000
    router_url: str = "http://127.0.0.1:4000"
    default_image: str = "ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x:latest"
    head_local: bool = False

    def is_head_local(self) -> bool:
        if self.head_local:
            return True
        if self.head_host in ("localhost", "127.0.0.1"):
            return True
        short_host = socket.gethostname().split(".")[0]
        return short_host == self.head_host.split(".")[0]


@dataclass(frozen=True)
class ModeSettings:
    max_model_len: int = 131072
    gpu_memory_utilization: float = 0.65
    extra_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    description: str
    hf_model: str
    served_model_name: str
    image: str
    default_mode: str
    kv_cache_dtype: str = "fp8_e4m3"
    local_dir: str | None = None
    extra_args: list[str] = field(default_factory=list)
    cluster: ModeSettings = field(default_factory=ModeSettings)
    solo: ModeSettings = field(default_factory=ModeSettings)
    source_path: Path | None = None

    def settings_for(self, mode: str) -> ModeSettings:
        if mode == "cluster":
            return self.cluster
        return self.solo


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    return val


def load_cluster_config(config_path: Path | None = None) -> ClusterConfig:
    path = config_path or Path(os.environ.get("SPARK_CTL_CONFIG", str(DEFAULT_CONFIG_PATH)))
    values: dict[str, str] = {}
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = _strip_quotes(val)

    return ClusterConfig(
        head_host=values.get("HEAD_HOST", "spark-head"),
        worker_host=values.get("WORKER_HOST", "spark-worker"),
        head_roce_ip=values.get("HEAD_ROCE_IP", "198.51.100.11"),
        worker_roce_ip=values.get("WORKER_ROCE_IP", "198.51.100.12"),
        head_socket_ifname=values.get("HEAD_SOCKET_IFNAME", "enp1s0f0np0"),
        worker_socket_ifname=values.get("WORKER_SOCKET_IFNAME", "enp1s0f1np1"),
        head_ib_hca=values.get("HEAD_IB_HCA", "rocep1s0f0,roceP2p1s0f0"),
        worker_ib_hca=values.get("WORKER_IB_HCA", "rocep1s0f1,roceP2p1s0f1"),
        master_port=int(values.get("MASTER_PORT", "29501")),
        vllm_port=int(values.get("VLLM_PORT", "8000")),
        router_url=values.get("ROUTER_URL", "http://127.0.0.1:4000"),
        default_image=values.get("DEFAULT_IMAGE", "ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x:latest"),
        head_local=values.get("HEAD_LOCAL", "0").lower() in ("1", "true", "yes"),
    )


def _parse_mode_settings(data: dict[str, Any] | None, fallback_len: int = 131072, fallback_util: float = 0.65) -> ModeSettings:
    if not data:
        return ModeSettings(max_model_len=fallback_len, gpu_memory_utilization=fallback_util)
    return ModeSettings(
        max_model_len=int(data.get("max_model_len", fallback_len)),
        gpu_memory_utilization=float(data.get("gpu_memory_utilization", fallback_util)),
        extra_args=[str(x) for x in data.get("extra_args", [])],
    )


def load_profile_file(path: Path, default_image: str) -> ModelProfile:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    name = str(raw.get("name") or path.stem)
    return ModelProfile(
        name=name,
        description=str(raw.get("description", "")),
        hf_model=str(raw["hf_model"]),
        served_model_name=str(raw.get("served_model_name") or raw["hf_model"]),
        image=str(raw.get("image") or default_image),
        default_mode=str(raw.get("default_mode", "solo")),
        kv_cache_dtype=str(raw.get("kv_cache_dtype", "fp8_e4m3")),
        local_dir=str(raw["local_dir"]) if raw.get("local_dir") else None,
        extra_args=[str(x) for x in raw.get("extra_args", [])],
        cluster=_parse_mode_settings(raw.get("cluster"), 131072, 0.65),
        solo=_parse_mode_settings(raw.get("solo"), 131072, 0.65),
        source_path=path,
    )


def load_profiles(default_image: str = "ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x:latest") -> dict[str, ModelProfile]:
    profiles: dict[str, ModelProfile] = {}
    search_dirs = [REPO_ROOT / "profiles", USER_PROFILES_DIR]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.toml")):
            prof = load_profile_file(path, default_image=default_image)
            profiles[prof.name] = prof
    return profiles


def hf_cache_dir_name(hf_model: str) -> str:
    return "models--" + hf_model.replace("/", "--")
