"""CLI implementation for spark-ctl."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import ClusterConfig, ModelProfile, REPO_ROOT, hf_cache_dir_name, load_cluster_config, load_profiles
from .quadlet import NodeWeightResolution, render_quadlet
from .sync import ensure_image_on_worker, run_node_cmd, sync_weights_to_worker


QUADLET_DIR_REL = ".config/containers/systemd"
BACKUP_DIR_REL = ".local/state/spark-ctl/backups"


def _probe_node(host: str, profiles: dict[str, ModelProfile], local: bool = False) -> dict[str, object]:
    """Query active service, NVRM version, and cached model availability on a node."""
    profile_specs = [
        {"name": p.name, "local_dir": p.local_dir, "hf_dir": hf_cache_dir_name(p.hf_model)}
        for p in profiles.values()
    ]
    probe_py = f"""
import glob, json, os, re, subprocess

def get_nvrm():
    try:
        txt = open("/proc/driver/nvidia/version").read()
        m = re.search(r"NVRM version:.*?(\\d+\\.\\d+(?:\\.\\d+)?)", txt)
        return m.group(1) if m else ""
    except Exception:
        return ""

def svc_state(unit):
    r = subprocess.run(["systemctl", "--user", "is-active", unit], text=True, capture_output=True)
    return r.stdout.strip() or r.stderr.strip()

def check_cached(spec):
    ld = spec.get("local_dir")
    if ld:
        mc = os.path.expanduser(f"~/model_cache/{{ld}}")
        if os.path.isfile(os.path.join(mc, "config.json")) and glob.glob(os.path.join(mc, "*.safetensors")):
            return "model_cache"
    hub_dir = os.path.expanduser(f"~/.cache/huggingface/hub/{{spec['hf_dir']}}")
    for snap in glob.glob(os.path.join(hub_dir, "snapshots", "*")):
        for f in os.listdir(snap):
            p = os.path.join(snap, f)
            if f.endswith(".safetensors") and os.path.exists(p):
                return "hf_cache"
    return "remote"

specs = json.loads({json.dumps(json.dumps(profile_specs))})
cached = {{s["name"]: check_cached(s) for s in specs}}
print(json.dumps({{
    "nvrm": get_nvrm(),
    "vllm": svc_state("vllm.service"),
    "vllm_worker": svc_state("vllm-worker.service"),
    "spark_router": svc_state("spark-router.service"),
    "praxis_ai": svc_state("praxis-ai.service"),
    "cached": cached,
}}))
"""
    res = run_node_cmd(host, f"python3 -c {shlex.quote(probe_py)}", local=local, check=True)
    return json.loads(res.stdout)


def _resolve_weights(profile: ModelProfile, cached_kind: str, force_offline: bool) -> NodeWeightResolution:
    if cached_kind == "model_cache" and profile.local_dir:
        return NodeWeightResolution(
            model_arg=f"/cache/models/{profile.local_dir}",
            offline=True,
            source="model_cache",
        )
    if cached_kind == "hf_cache":
        return NodeWeightResolution(
            model_arg=profile.hf_model,
            offline=True,
            source="hf_cache",
        )
    return NodeWeightResolution(
        model_arg=profile.hf_model,
        offline=force_offline,
        source="remote",
    )


def _deploy_driver_sync_script(host: str, local: bool = False) -> None:
    script_src = (REPO_ROOT / "bin" / "sync-nvidia-driver-libs.sh").read_text(encoding="utf-8")
    cmd = (
        "mkdir -p ~/.local/bin && "
        "cat > ~/.local/bin/sync-nvidia-driver-libs.sh && "
        "chmod 755 ~/.local/bin/sync-nvidia-driver-libs.sh"
    )
    if local:
        subprocess.run(["bash", "-lc", cmd], input=script_src, text=True, check=True)
    else:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, cmd],
            input=script_src,
            text=True,
            check=True,
        )


def _backup_quadlet(host: str, unit_file: str, local: bool = False) -> None:
    cmd = (
        f"mkdir -p ~/{BACKUP_DIR_REL} && "
        f"if [ -f ~/{QUADLET_DIR_REL}/{unit_file} ]; then "
        f"cp -f ~/{QUADLET_DIR_REL}/{unit_file} ~/{BACKUP_DIR_REL}/{unit_file}.bak; "
        f"else rm -f ~/{BACKUP_DIR_REL}/{unit_file}.bak; fi"
    )
    run_node_cmd(host, cmd, local=local, check=True)


def _write_quadlet(host: str, unit_file: str, content: str, local: bool = False) -> None:
    cmd = f"mkdir -p ~/{QUADLET_DIR_REL} && cat > ~/{QUADLET_DIR_REL}/{unit_file}"
    if local:
        subprocess.run(["bash", "-lc", cmd], input=content, text=True, check=True)
    else:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, cmd],
            input=content,
            text=True,
            check=True,
        )


def _remove_quadlet(host: str, unit_file: str, local: bool = False) -> None:
    run_node_cmd(host, f"rm -f ~/{QUADLET_DIR_REL}/{unit_file}", local=local, check=True)


def _wait_router(cfg: ClusterConfig, expected_models: list[str], timeout_s: int = 600) -> bool:
    url = f"{cfg.router_url.rstrip('/')}/status?refresh=true"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            live_ids = {m["id"] for m in data.get("models", [])}
            if all(exp in live_ids for exp in expected_models):
                return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(3)
    return False


def _cmd_list(args: argparse.Namespace, cfg: ClusterConfig, profiles: dict[str, ModelProfile]) -> int:
    head_info = _probe_node(cfg.head_host, profiles, local=cfg.is_head_local())
    worker_info = _probe_node(cfg.worker_host, profiles, local=False)
    head_cached: dict[str, str] = head_info["cached"]  # type: ignore[assignment]
    worker_cached: dict[str, str] = worker_info["cached"]  # type: ignore[assignment]

    print(f"{'PROFILE':20s} {'MODE':8s} {'HEAD':12s} {'WORKER':12s} {'HF MODEL'}")
    for name, p in profiles.items():
        hc = head_cached.get(name, "remote")
        wc = worker_cached.get(name, "remote")
        print(f"{name:20s} {p.default_mode:8s} {hc:12s} {wc:12s} {p.hf_model}")
    return 0


def _cmd_status(args: argparse.Namespace, cfg: ClusterConfig, profiles: dict[str, ModelProfile]) -> int:
    head_info = _probe_node(cfg.head_host, profiles, local=cfg.is_head_local())
    worker_info = _probe_node(cfg.worker_host, profiles, local=False)
    print(f"Head   ({cfg.head_host}): vllm={head_info['vllm']} router={head_info['spark_router']} praxis={head_info.get('praxis_ai', 'unknown')} nvrm={head_info['nvrm']}")
    print(f"Worker ({cfg.worker_host}): vllm-worker={worker_info['vllm_worker']} nvrm={worker_info['nvrm']}")

    url = f"{cfg.router_url.rstrip('/')}/status?refresh=true"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        print(f"Router ({cfg.router_url}): {data.get('status')} | primary={data.get('primary_model')}")
        for b in data.get("backends", []):
            state = "UP" if b.get("up") else "down"
            print(f"  backend {b['name']:16s} ({b['node']:10s}) {state:4s} {b.get('latency_ms')}ms")
    except Exception as exc:
        print(f"Router ({cfg.router_url}): unreachable ({exc})")
    return 0


def _cmd_render(args: argparse.Namespace, cfg: ClusterConfig, profiles: dict[str, ModelProfile]) -> int:
    p = profiles.get(args.profile)
    if not p:
        print(f"Unknown profile: {args.profile}", file=sys.stderr)
        return 2
    mode = args.mode or p.default_mode
    role = args.role
    host = cfg.head_host if role == "head" else cfg.worker_host
    local = cfg.is_head_local() if role == "head" else False
    info = _probe_node(host, profiles, local=local)
    weights = _resolve_weights(p, info["cached"][p.name], force_offline=args.offline)  # type: ignore[index]
    print(render_quadlet(p, cfg, weights, str(info["nvrm"]), mode=mode, role=role, force_offline=args.offline or None))
    return 0


def _cmd_sync(args: argparse.Namespace, cfg: ClusterConfig, profiles: dict[str, ModelProfile]) -> int:
    p = profiles.get(args.profile)
    if not p:
        print(f"Unknown profile: {args.profile}", file=sys.stderr)
        return 2
    print(f"Syncing {p.name} ({p.hf_model}) to {cfg.worker_host} over {cfg.worker_roce_ip}...")
    detail = sync_weights_to_worker(p, cfg, dry_run=args.dry_run)
    print(f"Synced weights: {detail}")
    if not args.dry_run and not args.skip_image:
        if ensure_image_on_worker(p.image, cfg):
            print(f"Synced image {p.image} to {cfg.worker_host}")
    return 0


def _apply_cluster(p: ModelProfile, cfg: ClusterConfig, profiles: dict[str, ModelProfile], wait: bool, force_offline: bool, no_sync: bool) -> int:
    head_local = cfg.is_head_local()
    head_info = _probe_node(cfg.head_host, profiles, local=head_local)
    worker_info = _probe_node(cfg.worker_host, profiles, local=False)

    head_cached = head_info["cached"][p.name]  # type: ignore[index]
    worker_cached = worker_info["cached"][p.name]  # type: ignore[index]

    if not no_sync and head_cached != "remote" and worker_cached == "remote":
        print(f"Worker missing {p.name}; syncing over {cfg.worker_roce_ip}...")
        sync_weights_to_worker(p, cfg)
        worker_info = _probe_node(cfg.worker_host, profiles, local=False)
        worker_cached = worker_info["cached"][p.name]  # type: ignore[index]

    ensure_image_on_worker(p.image, cfg)

    head_weights = _resolve_weights(p, head_cached, force_offline)
    worker_weights = _resolve_weights(p, worker_cached, force_offline)
    if head_weights.source == "remote" or worker_weights.source == "remote":
        print(f"WARNING: Weights for {p.hf_model} not cached locally on one/both nodes; HF_HUB_OFFLINE=0.", file=sys.stderr)

    _deploy_driver_sync_script(cfg.head_host, local=head_local)
    _deploy_driver_sync_script(cfg.worker_host, local=False)

    _backup_quadlet(cfg.head_host, "vllm.container", local=head_local)
    _backup_quadlet(cfg.worker_host, "vllm-worker.container", local=False)

    head_unit = render_quadlet(p, cfg, head_weights, str(head_info["nvrm"]), mode="cluster", role="head", force_offline=force_offline or None)
    worker_unit = render_quadlet(p, cfg, worker_weights, str(worker_info["nvrm"]), mode="cluster", role="worker", force_offline=force_offline or None)

    print(f"Stopping existing vLLM services for cluster switch -> {p.name}...")
    run_node_cmd(cfg.head_host, "systemctl --user stop vllm.service || true", local=head_local, check=False)
    run_node_cmd(cfg.worker_host, "systemctl --user stop vllm-worker.service || true", local=False, check=False)

    _write_quadlet(cfg.worker_host, "vllm-worker.container", worker_unit, local=False)
    _write_quadlet(cfg.head_host, "vllm.container", head_unit, local=head_local)

    print(f"Starting worker ({cfg.worker_host}) then head ({cfg.head_host})...")
    run_node_cmd(cfg.worker_host, "systemctl --user daemon-reload && systemctl --user start vllm-worker.service", local=False)
    run_node_cmd(cfg.head_host, "systemctl --user daemon-reload && systemctl --user start vllm.service", local=head_local)

    if wait:
        print(f"Waiting for {p.served_model_name} via {cfg.router_url}...")
        if _wait_router(cfg, [p.served_model_name]):
            print(f"Ready: {p.served_model_name} (TP=2 cluster)")
            return 0
        print("Timed out waiting for router health; check journalctl --user -u vllm.service", file=sys.stderr)
        return 1
    return 0


def _apply_solo(p: ModelProfile, cfg: ClusterConfig, profiles: dict[str, ModelProfile], wait: bool, force_offline: bool) -> int:
    head_local = cfg.is_head_local()
    head_info = _probe_node(cfg.head_host, profiles, local=head_local)
    head_weights = _resolve_weights(p, head_info["cached"][p.name], force_offline)  # type: ignore[index]
    if head_weights.source == "remote":
        print(f"WARNING: Weights for {p.hf_model} not cached locally on head; HF_HUB_OFFLINE=0.", file=sys.stderr)

    _deploy_driver_sync_script(cfg.head_host, local=head_local)
    _backup_quadlet(cfg.head_host, "vllm.container", local=head_local)
    _backup_quadlet(cfg.worker_host, "vllm-worker.container", local=False)

    print(f"Stopping worker ({cfg.worker_host}) and head ({cfg.head_host}) for solo switch -> {p.name}...")
    run_node_cmd(cfg.worker_host, "systemctl --user stop vllm-worker.service || true", local=False, check=False)
    _remove_quadlet(cfg.worker_host, "vllm-worker.container", local=False)
    run_node_cmd(cfg.worker_host, "systemctl --user daemon-reload", local=False)

    head_unit = render_quadlet(p, cfg, head_weights, str(head_info["nvrm"]), mode="solo", role="head", force_offline=force_offline or None)
    run_node_cmd(cfg.head_host, "systemctl --user stop vllm.service || true", local=head_local, check=False)
    _write_quadlet(cfg.head_host, "vllm.container", head_unit, local=head_local)
    run_node_cmd(cfg.head_host, "systemctl --user daemon-reload && systemctl --user start vllm.service", local=head_local)

    if wait:
        print(f"Waiting for {p.served_model_name} via {cfg.router_url}...")
        if _wait_router(cfg, [p.served_model_name]):
            print(f"Ready: {p.served_model_name} (solo on {cfg.head_host})")
            return 0
        print("Timed out waiting for router health; check journalctl --user -u vllm.service", file=sys.stderr)
        return 1
    return 0


def _apply_split(head_p: ModelProfile, worker_p: ModelProfile, cfg: ClusterConfig, profiles: dict[str, ModelProfile], wait: bool, force_offline: bool) -> int:
    head_local = cfg.is_head_local()
    head_info = _probe_node(cfg.head_host, profiles, local=head_local)
    worker_info = _probe_node(cfg.worker_host, profiles, local=False)

    head_weights = _resolve_weights(head_p, head_info["cached"][head_p.name], force_offline)  # type: ignore[index]
    worker_weights = _resolve_weights(worker_p, worker_info["cached"][worker_p.name], force_offline)  # type: ignore[index]
    ensure_image_on_worker(worker_p.image, cfg)

    _deploy_driver_sync_script(cfg.head_host, local=head_local)
    _deploy_driver_sync_script(cfg.worker_host, local=False)
    _backup_quadlet(cfg.head_host, "vllm.container", local=head_local)
    _backup_quadlet(cfg.worker_host, "vllm-worker.container", local=False)

    head_unit = render_quadlet(head_p, cfg, head_weights, str(head_info["nvrm"]), mode="split", role="head", force_offline=force_offline or None)
    worker_unit = render_quadlet(worker_p, cfg, worker_weights, str(worker_info["nvrm"]), mode="split", role="worker", force_offline=force_offline or None)

    run_node_cmd(cfg.head_host, "systemctl --user stop vllm.service || true", local=head_local, check=False)
    run_node_cmd(cfg.worker_host, "systemctl --user stop vllm-worker.service || true", local=False, check=False)

    _write_quadlet(cfg.head_host, "vllm.container", head_unit, local=head_local)
    _write_quadlet(cfg.worker_host, "vllm-worker.container", worker_unit, local=False)

    run_node_cmd(cfg.head_host, "systemctl --user daemon-reload && systemctl --user start vllm.service", local=head_local)
    run_node_cmd(cfg.worker_host, "systemctl --user daemon-reload && systemctl --user start vllm-worker.service", local=False)

    if wait:
        expected = list(dict.fromkeys([head_p.served_model_name, worker_p.served_model_name]))
        print(f"Waiting for split models {expected} via {cfg.router_url}...")
        if _wait_router(cfg, expected):
            print(f"Ready: {head_p.served_model_name} ({cfg.head_host}) + {worker_p.served_model_name} ({cfg.worker_host})")
            return 0
        print("Timed out waiting for split models; check journalctl logs.", file=sys.stderr)
        return 1
    return 0


def _cmd_rollback(args: argparse.Namespace, cfg: ClusterConfig) -> int:
    head_local = cfg.is_head_local()
    print(f"Rolling back Quadlets on {cfg.head_host} and {cfg.worker_host}...")
    run_node_cmd(cfg.head_host, "systemctl --user stop vllm.service || true", local=head_local, check=False)
    run_node_cmd(cfg.worker_host, "systemctl --user stop vllm-worker.service || true", local=False, check=False)

    run_node_cmd(
        cfg.head_host,
        f"if [ -f ~/{BACKUP_DIR_REL}/vllm.container.bak ]; then "
        f"cp -f ~/{BACKUP_DIR_REL}/vllm.container.bak ~/{QUADLET_DIR_REL}/vllm.container && "
        f"systemctl --user daemon-reload && systemctl --user start vllm.service; fi",
        local=head_local,
    )
    run_node_cmd(
        cfg.worker_host,
        f"if [ -f ~/{BACKUP_DIR_REL}/vllm-worker.container.bak ]; then "
        f"cp -f ~/{BACKUP_DIR_REL}/vllm-worker.container.bak ~/{QUADLET_DIR_REL}/vllm-worker.container && "
        f"systemctl --user daemon-reload && systemctl --user start vllm-worker.service; "
        f"else rm -f ~/{QUADLET_DIR_REL}/vllm-worker.container && systemctl --user daemon-reload; fi",
        local=False,
    )
    print("Rollback triggered.")
    return 0


def _cmd_logs(args: argparse.Namespace, cfg: ClusterConfig) -> int:
    role = args.node
    host = cfg.head_host if role == "head" else cfg.worker_host
    unit = "vllm.service" if role == "head" else "vllm-worker.service"
    local = cfg.is_head_local() if role == "head" else False
    follow = "-f" if args.follow else f"-n {int(args.lines)} --no-pager"
    run_node_cmd(host, f"journalctl --user -u {unit} {follow}", local=local, check=False, capture=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spark-ctl", description="DGX Spark vLLM model profile & Quadlet manager")
    parser.add_argument("--config", type=Path, default=None, help="Path to cluster.env")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show head/worker service and router status")
    sub.add_parser("list", help="List available model profiles and cache presence")

    for name in ("use", "cluster", "solo"):
        sp = sub.add_parser(name, help=f"Switch model in {name} mode")
        sp.add_argument("profile", help="Profile name (from profiles/*.toml)")
        sp.add_argument("--no-wait", action="store_true", help="Do not wait for router readiness")
        sp.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE=1")
        if name in ("use", "cluster"):
            sp.add_argument("--no-sync", action="store_true", help="Skip auto-syncing weights to worker")

    sp_split = sub.add_parser("split", help="Run two independent TP=1 models simultaneously (head + worker)")
    sp_split.add_argument("head_profile", help="Profile for head node")
    sp_split.add_argument("worker_profile", help="Profile for worker node")
    sp_split.add_argument("--no-wait", action="store_true", help="Do not wait for router readiness")
    sp_split.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE=1")

    sp_sync = sub.add_parser("sync", help="Sync cached model weights from head to worker over RoCE")
    sp_sync.add_argument("profile", help="Profile name")
    sp_sync.add_argument("--dry-run", action="store_true", help="Preview rsync without transferring")
    sp_sync.add_argument("--skip-image", action="store_true", help="Skip container image check/transfer")

    sp_render = sub.add_parser("render", help="Print rendered Quadlet for a profile")
    sp_render.add_argument("profile", help="Profile name")
    sp_render.add_argument("--mode", choices=["cluster", "solo", "split"], default=None)
    sp_render.add_argument("--role", choices=["head", "worker"], default="head")
    sp_render.add_argument("--offline", action="store_true")

    sub.add_parser("rollback", help="Restore previous Quadlet units on head and worker")

    sp_logs = sub.add_parser("logs", help="View vLLM journalctl logs")
    sp_logs.add_argument("node", nargs="?", choices=["head", "worker"], default="head")
    sp_logs.add_argument("-f", "--follow", action="store_true")
    sp_logs.add_argument("-n", "--lines", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_cluster_config(args.config)
    profiles = load_profiles(default_image=cfg.default_image)

    if args.cmd == "list":
        return _cmd_list(args, cfg, profiles)
    if args.cmd == "status":
        return _cmd_status(args, cfg, profiles)
    if args.cmd == "render":
        return _cmd_render(args, cfg, profiles)
    if args.cmd == "sync":
        return _cmd_sync(args, cfg, profiles)
    if args.cmd == "rollback":
        return _cmd_rollback(args, cfg)
    if args.cmd == "logs":
        return _cmd_logs(args, cfg)

    if args.cmd in ("use", "cluster", "solo"):
        p = profiles.get(args.profile)
        if not p:
            print(f"Unknown profile: {args.profile}", file=sys.stderr)
            return 2
        mode = p.default_mode if args.cmd == "use" else args.cmd
        wait = not args.no_wait
        if mode == "cluster":
            return _apply_cluster(p, cfg, profiles, wait=wait, force_offline=args.offline, no_sync=getattr(args, "no_sync", False))
        return _apply_solo(p, cfg, profiles, wait=wait, force_offline=args.offline)

    if args.cmd == "split":
        hp = profiles.get(args.head_profile)
        wp = profiles.get(args.worker_profile)
        if not hp or not wp:
            print("Unknown head or worker profile.", file=sys.stderr)
            return 2
        return _apply_split(hp, wp, cfg, profiles, wait=not args.no_wait, force_offline=args.offline)

    return 2
