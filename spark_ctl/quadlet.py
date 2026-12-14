"""Deterministic Podman Quadlet renderer for DGX Spark vLLM deployments."""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from .config import ClusterConfig, ModelProfile


@dataclass(frozen=True)
class NodeWeightResolution:
    model_arg: str
    offline: bool
    source: str  # "model_cache", "hf_cache", or "remote"


def _driver_lib_volumes(nvrm_version: str) -> list[str]:
    vols = [
        "%h/.local/lib/nvidia-active/libnvidia-ml.so:/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:ro",
        "%h/.local/lib/nvidia-active/libnvidia-ml.so:/usr/lib/aarch64-linux-gnu/libnvidia-ml.so:ro",
        "%h/.local/lib/nvidia-active/libnvidia-ml.so:/usr/local/nvidia/lib64/libnvidia-ml.so.1:ro",
        "%h/.local/lib/nvidia-active/libcuda.so:/usr/lib/aarch64-linux-gnu/libcuda.so.1:ro",
        "%h/.local/lib/nvidia-active/libcuda.so:/usr/lib/aarch64-linux-gnu/libcuda.so:ro",
        "%h/.local/lib/nvidia-active/libcuda.so:/usr/local/nvidia/lib64/libcuda.so.1:ro",
        "%h/.local/lib/nvidia-active/libnvidia-ptxjitcompiler.so:/usr/lib/aarch64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro",
        "%h/.local/lib/nvidia-active/libnvidia-ptxjitcompiler.so:/usr/lib/aarch64-linux-gnu/libnvidia-ptxjitcompiler.so:ro",
        "%h/.local/lib/nvidia-active/libnvidia-ptxjitcompiler.so:/usr/local/nvidia/lib64/libnvidia-ptxjitcompiler.so.1:ro",
        "%h/.local/lib/nvidia-active/libnvidia-nvvm.so:/usr/lib/aarch64-linux-gnu/libnvidia-nvvm.so.4:ro",
        "%h/.local/lib/nvidia-active/libnvidia-nvvm.so:/usr/lib/aarch64-linux-gnu/libnvidia-nvvm.so:ro",
        "%h/.local/lib/nvidia-active/libnvidia-nvvm70.so.4:/usr/lib/aarch64-linux-gnu/libnvidia-nvvm70.so.4:ro",
    ]
    if nvrm_version:
        vols.extend([
            f"%h/.local/lib/nvidia-active/libnvidia-gpucomp.so:/usr/lib/aarch64-linux-gnu/libnvidia-gpucomp.so.{nvrm_version}:ro",
            f"%h/.local/lib/nvidia-active/libnvidia-tls.so:/usr/lib/aarch64-linux-gnu/libnvidia-tls.so.{nvrm_version}:ro",
        ])
    return vols


def _build_exec_cmd(
    profile: ModelProfile,
    cfg: ClusterConfig,
    weights: NodeWeightResolution,
    mode: str,
    role: str,
) -> str:
    mode_cfg = profile.settings_for("cluster" if mode == "cluster" else "solo")
    args: list[str] = ["vllm", "serve", weights.model_arg]
    if weights.model_arg != profile.served_model_name:
        args.extend(["--served-model-name", profile.served_model_name])

    if mode == "cluster":
        rank = "0" if role == "head" else "1"
        if role == "head":
            args.extend(["--host", "0.0.0.0", "--port", str(cfg.vllm_port)])
        args.extend([
            "-tp", "2",
            "--nnodes", "2",
            "--node-rank", rank,
            "--master-addr", cfg.head_roce_ip,
            "--master-port", str(cfg.master_port),
        ])
        if role == "worker":
            args.append("--headless")
    else:
        args.extend(["--host", "0.0.0.0", "--port", str(cfg.vllm_port)])

    args.extend([
        "--kv-cache-dtype", profile.kv_cache_dtype,
        "--max-model-len", str(mode_cfg.max_model_len),
        "--gpu-memory-utilization", str(mode_cfg.gpu_memory_utilization),
    ])
    args.extend(profile.extra_args)
    args.extend(mode_cfg.extra_args)
    return " ".join(shlex.quote(a) if any(c in a for c in " \t'\"") else a for a in args)


def render_quadlet(
    profile: ModelProfile,
    cfg: ClusterConfig,
    weights: NodeWeightResolution,
    nvrm_version: str,
    mode: str,
    role: str = "head",
    force_offline: bool | None = None,
) -> str:
    """Render a Podman Quadlet (.container) unit for head or worker node."""
    if mode not in ("cluster", "solo", "split"):
        raise ValueError(f"Unsupported mode: {mode}")
    if role not in ("head", "worker"):
        raise ValueError(f"Unsupported role: {role}")

    container_name = "vllm" if role == "head" else "vllm-worker"
    offline_val = "1" if (force_offline if force_offline is not None else weights.offline) else "0"

    if mode == "cluster":
        desc_role = "Head (Rank 0 / 200G RoCE)" if role == "head" else "Worker (Rank 1 / 200G RoCE)"
    elif mode == "split":
        desc_role = f"Split ({role})"
    else:
        desc_role = "Solo (TP=1)"

    lines: list[str] = [
        f"# Managed by spark-ctl (profile={profile.name}, mode={mode}, role={role})",
        "[Unit]",
        f"Description=vLLM {profile.name} {desc_role}",
        "After=network-online.target",
        "",
        "[Container]",
        f"Image={profile.image}",
        f"ContainerName={container_name}",
        "Network=host",
        "ShmSize=32g",
        "AddCapability=IPC_LOCK",
        "SecurityLabelDisable=true",
        "EnvironmentFile=%h/.config/vllm/hf.env",
        "Environment=VLLM_CACHE_ROOT=/cache/vllm",
        "Environment=HF_HOME=/cache/huggingface",
        f"Environment=HF_HUB_OFFLINE={offline_val}",
        "Environment=NVIDIA_VISIBLE_DEVICES=all",
        "Environment=NVIDIA_DRIVER_CAPABILITIES=all",
        "Environment=TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu",
        "Environment=LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64",
        "Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    ]

    if mode == "cluster":
        roce_ip = cfg.head_roce_ip if role == "head" else cfg.worker_roce_ip
        ifname = cfg.head_socket_ifname if role == "head" else cfg.worker_socket_ifname
        ib_hca = cfg.head_ib_hca if role == "head" else cfg.worker_ib_hca
        lines.extend([
            f"Environment=VLLM_HOST_IP={roce_ip}",
            f"Environment=NCCL_SOCKET_IFNAME={ifname}",
            f"Environment=GLOO_SOCKET_IFNAME={ifname}",
            f"Environment=TP_SOCKET_IFNAME={ifname}",
            f"Environment=UCX_NET_DEVICES={ifname}",
            f"Environment=NCCL_IB_HCA={ib_hca}",
            "Environment=NCCL_IB_DISABLE=0",
            "Environment=NCCL_IGNORE_CPU_AFFINITY=1",
            "Environment=NCCL_DEBUG=WARN",
            "Environment=VLLM_ENABLE_ROCE_ALLREDUCE=1",
        ])

    lines.extend([
        "Volume=%h/model_cache:/cache/models:ro",
        "Volume=%h/.cache/huggingface:/cache/huggingface:rw",
        "Volume=%h/.cache/vllm:/cache/vllm:rw",
        "Volume=%h/.cache/b12x:/root/.cache/b12x:rw",
        "Volume=%h/.cache/flashinfer:/root/.cache/flashinfer:rw",
    ])
    for vol in _driver_lib_volumes(nvrm_version):
        lines.append(f"Volume={vol}")

    lines.extend([
        "AddDevice=/dev/nvidia0",
        "AddDevice=/dev/nvidiactl",
        "AddDevice=/dev/nvidia-uvm",
        "AddDevice=/dev/nvidia-uvm-tools",
    ])
    if mode == "cluster":
        lines.append("AddDevice=/dev/infiniband")

    exec_cmd = _build_exec_cmd(profile, cfg, weights, mode=mode, role=role)
    lines.extend([
        f"Exec={exec_cmd}",
        "",
        "[Service]",
        "ExecStartPre=%h/.local/bin/sync-nvidia-driver-libs.sh",
        "Restart=always",
        "RestartSec=5",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ])
    return "\n".join(lines)
