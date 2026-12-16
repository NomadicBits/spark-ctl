# spark-ctl

Declarative vLLM model profile manager, 200G ConnectX-7 RoCE weight syncer, and unified OpenAI/LiteLLM/Ollama model router for dual **NVIDIA DGX Spark (Grace-Blackwell GB10)** clusters.

## Architecture

`spark-ctl` decouples static node plumbing (rootless Podman Quadlets, ConnectX-7 RoCE interfaces, dynamic NVIDIA host driver mounts) from lightweight TOML model profiles (`profiles/*.toml`).

### Operating Modes

1. **`cluster` (`TP=2` over 200G RoCE)**
   - Shards 120B–235B MoE models across both DGX Sparks (`--nnodes 2 -tp 2`) using PyTorch/NCCL + `B12X_ROCENANTE` one-shot RoCE collectives.
   - Automatically syncs missing `~/model_cache` or `~/.cache/huggingface/hub` weights (including resolved `hub/blobs/*`) from Head to Worker over the dedicated ConnectX-7 link.
2. **`solo` (`TP=1` on Head, Worker idle)**
   - Stops `vllm-worker.service` on the Worker node and boots a standalone `TP=1` model on the Head node.
3. **`split` (`TP=1` Head + `TP=1` Worker)**
   - Runs two independent `TP=1` models simultaneously across both nodes (`spark-router` exposes both endpoints concurrently and round-robins if both nodes serve the same model ID).

## Quickstart

1. Copy the example configuration files:
   ```bash
   mkdir -p ~/.config/spark-ctl ~/.config/vllm
   cp examples/cluster.env.example ~/.config/spark-ctl/cluster.env
   chmod 600 ~/.config/spark-ctl/cluster.env
   ```
2. Edit `~/.config/spark-ctl/cluster.env` with your SSH aliases, RoCE IPs, and QSFP interface names.
3. Add `bin/spark-ctl` and `bin/spark-models` to your `PATH` (e.g., symlink into `~/.local/bin/`).

## CLI Reference

```bash
spark-ctl list                          # List profiles and cache presence on Head & Worker
spark-ctl status                        # Inspect systemd units and spark-router backends
spark-ctl use <profile>                 # Switch using profile's default_mode
spark-ctl cluster <profile>             # Deploy 2-node TP=2 RoCE cluster
spark-ctl solo <profile>                # Deploy standalone TP=1 on Head (Worker idle)
spark-ctl split <head> <worker>         # Run two independent TP=1 models simultaneously
spark-ctl sync <profile>                # Sync weights + container image to Worker over RoCE
spark-ctl render <profile>              # Print generated Quadlet unit
spark-ctl rollback                      # Restore previous Quadlets on both nodes
spark-ctl logs [head|worker] [-f]       # Tail journalctl logs
```

## Unified Router (`router/`)

`router/router.py` provides a lightweight FastAPI proxy on port `4000` exposing:
- OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`)
- LiteLLM (`/v1/model/info`)
- Ollama (`/api/tags`, `/api/show`, `/api/version`)
- Dynamic `spark/auto`, `spark/fast`, and `spark/thinking` aliases

Configure backends via `~/.config/spark-ctl/router.env` (see `examples/router.env.example`).

## Praxis AI Gateway (`praxis/`)

`praxis/` provides a native container build script (`praxis/build-praxis.sh`), Podman Quadlet (`praxis/praxis-ai.container`), and multi-protocol gateway configuration (`praxis/praxis-ai.yaml`) for [Praxis AI](https://github.com/praxis-proxy/ai) (`v0.15.1`).

Layered in front of `spark-router` (`127.0.0.1:4000`), Praxis AI exposes port `4080` for:
- **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) for Claude Code
- **OpenAI Responses** (`/v1/responses`) for Codex
- **OpenAI Chat Completions** (`/v1/chat/completions`) for OpenCode / Open WebUI
- **Prometheus Telemetry** (`127.0.0.1:9901/metrics` + `/healthy`) with `time_to_first_token` and `inflight_tracker` metrics
