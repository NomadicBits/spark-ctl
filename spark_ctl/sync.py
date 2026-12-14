"""200G ConnectX-7 RoCE model weight and container image synchronization."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

from .config import ClusterConfig, ModelProfile, hf_cache_dir_name


def run_node_cmd(host: str, command: str, local: bool = False, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess[str]:
    if local:
        return subprocess.run(
            ["bash", "-lc", command],
            check=check,
            text=True,
            capture_output=capture,
        )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, command],
        check=check,
        text=True,
        capture_output=capture,
    )


def sync_weights_to_worker(profile: ModelProfile, cfg: ClusterConfig, dry_run: bool = False) -> str:
    """Sync model weights from head to worker over the dedicated RoCE IP."""
    head_local = cfg.is_head_local()
    target_ip = cfg.worker_roce_ip

    # 1. Check ~/model_cache/<local_dir> first
    if profile.local_dir:
        check_mc = (
            f"test -f \"$HOME/model_cache/{profile.local_dir}/config.json\" "
            f"&& compgen -G \"$HOME/model_cache/{profile.local_dir}/*.safetensors\" >/dev/null"
        )
        res = run_node_cmd(cfg.head_host, check_mc, local=head_local, check=False)
        if res.returncode == 0:
            rsync_flags = "-a --info=progress2" + (" --dry-run" if dry_run else "")
            cmd = (
                f"ssh -o BatchMode=yes {shlex.quote(target_ip)} "
                f"\"mkdir -p ~/model_cache/{shlex.quote(profile.local_dir)}\" && "
                f"rsync {rsync_flags} -e 'ssh -o BatchMode=yes' "
                f"\"$HOME/model_cache/{profile.local_dir}/\" "
                f"{shlex.quote(target_ip)}:\"~/model_cache/{profile.local_dir}/\""
            )
            run_node_cmd(cfg.head_host, cmd, local=head_local, check=True, capture=False)
            return f"model_cache/{profile.local_dir}"

    # 2. Check ~/.cache/huggingface/hub/models--<org>--<repo> and resolve hub/blobs/*
    cache_dir = hf_cache_dir_name(profile.hf_model)
    resolve_py = f"""
import glob, os, sys
hub = os.path.expanduser("~/.cache/huggingface/hub")
model_dir = os.path.join(hub, {cache_dir!r})
if not os.path.isdir(model_dir):
    sys.exit(2)
snaps = glob.glob(os.path.join(model_dir, "snapshots", "*"))
has_weights = False
rel_paths = [{cache_dir!r}]
seen = set(rel_paths)
for s in snaps:
    for root, _, files in os.walk(s):
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.exists(p):
                if fn.endswith(".safetensors"):
                    has_weights = True
                real = os.path.realpath(p)
                if real.startswith(hub + os.sep):
                    rel = os.path.relpath(real, hub)
                    if rel not in seen:
                        seen.add(rel)
                        rel_paths.append(rel)
if not has_weights:
    sys.exit(3)
for item in rel_paths:
    print(item)
"""
    res = run_node_cmd(cfg.head_host, f"python3 -c {shlex.quote(resolve_py)}", local=head_local, check=False)
    if res.returncode == 2:
        raise RuntimeError(f"Model {profile.hf_model} is not cached on head ({cfg.head_host}).")
    if res.returncode == 3:
        raise RuntimeError(
            f"Model {profile.hf_model} on head ({cfg.head_host}) has no complete .safetensors weights (metadata-only stub)."
        )
    if res.returncode != 0:
        raise RuntimeError(f"Failed inspecting HF cache on head: {res.stderr.strip()}")

    rel_items = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    rsync_flags = "-aR --info=progress2" + (" --dry-run" if dry_run else "")
    quoted_items = " ".join(shlex.quote(item) for item in rel_items)
    cmd = (
        f"ssh -o BatchMode=yes {shlex.quote(target_ip)} \"mkdir -p ~/.cache/huggingface/hub\" && "
        f"cd \"$HOME/.cache/huggingface/hub\" && "
        f"rsync {rsync_flags} -e 'ssh -o BatchMode=yes' {quoted_items} "
        f"{shlex.quote(target_ip)}:~/.cache/huggingface/hub/"
    )
    run_node_cmd(cfg.head_host, cmd, local=head_local, check=True, capture=False)
    return f"hf_cache/{cache_dir} ({len(rel_items)} paths)"


def ensure_image_on_worker(image: str, cfg: ClusterConfig) -> bool:
    """Ensure container image exists on worker; stream from head over RoCE if needed."""
    check = run_node_cmd(cfg.worker_host, f"podman image exists {shlex.quote(image)}", check=False)
    if check.returncode == 0:
        return False

    head_has = run_node_cmd(
        cfg.head_host,
        f"podman image exists {shlex.quote(image)}",
        local=cfg.is_head_local(),
        check=False,
    )
    if head_has.returncode == 0:
        stream_cmd = (
            f"podman save {shlex.quote(image)} | "
            f"ssh -o BatchMode=yes {shlex.quote(cfg.worker_roce_ip)} podman load"
        )
        run_node_cmd(cfg.head_host, stream_cmd, local=cfg.is_head_local(), check=True, capture=False)
        return True

    run_node_cmd(cfg.worker_host, f"podman pull {shlex.quote(image)}", check=True, capture=False)
    return True
