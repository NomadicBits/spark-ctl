"""Unified Dynamic Model Router for DGX Spark Clusters."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import os
import re
import time
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("spark-router")


def _parse_backends(raw: str) -> list[tuple[str, str, str]]:
    backends: list[tuple[str, str, str]] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split("|")]
        if len(parts) != 3:
            logger.warning("Ignoring malformed backend entry %r (expected name|url|node)", entry)
            continue
        backends.append((parts[0], parts[1], parts[2]))
    return backends or [("head-vllm", "http://127.0.0.1:8000/v1", "spark-head")]


DEFAULT_BACKENDS = _parse_backends(
    os.getenv("SPARK_ROUTER_BACKENDS", "head-vllm|http://127.0.0.1:8000/v1|spark-head")
)

CACHE_TTL = float(os.getenv("SPARK_ROUTER_TTL", "3.0"))
PROBE_TIMEOUT = float(os.getenv("SPARK_ROUTER_PROBE_TIMEOUT", "1.5"))

app = FastAPI(title="DGX Spark Unified Model Router")

_cache_lock = asyncio.Lock()
_rr_counter = itertools.count()
_cache_state: dict[str, Any] = {
    "ts": 0.0,
    "backends": [],
    "models": [],
    "model_map": {},
    "replicas_map": {},
    "primary": None,
}

_proxy_client: httpx.AsyncClient | None = None


def _get_proxy_client() -> httpx.AsyncClient:
    global _proxy_client
    if _proxy_client is None:
        _proxy_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=20.0)
        )
    return _proxy_client


def _infer_caps(model_id: str) -> dict[str, bool]:
    low = model_id.lower()
    is_emb = any(k in low for k in ("embed", "rerank", "bge-"))
    supports_vision = any(
        k in low for k in ("vl", "qwen3.5", "qwen3.6", "qwen3.8", "gemma-4", "gemma4", "pixtral", "omni", "vision")
    )
    supports_reasoning = any(
        k in low for k in ("qwen3", "deepseek-r1", "deepseek-v", "thinking", "nemotron", "glm", "minimax", "kimi", "gpt-oss")
    )
    return {
        "is_embedding": is_emb,
        "supports_vision": supports_vision,
        "supports_reasoning": supports_reasoning,
    }


def _ollama_details(m: dict[str, Any]) -> dict[str, Any]:
    ref = (m.get("upstream_model") or m["id"]).lower()
    family = "llm"
    for candidate in ("qwen3", "qwen2", "llama", "gemma", "deepseek", "mistral", "glm", "nemotron"):
        if candidate in ref:
            family = candidate
            break
    param_match = re.search(r"(\d+(?:\.\d+)?)\s*[bm]\b", ref, re.IGNORECASE)
    param_size = param_match.group(0).upper() if param_match else "unknown"
    if "nvfp4" in ref:
        quant = "NVFP4"
        fmt = "nvfp4"
    elif "fp8" in ref:
        quant = "FP8"
        fmt = "fp8"
    elif "awq" in ref:
        quant = "AWQ"
        fmt = "awq"
    elif "gguf" in ref:
        quant = "GGUF"
        fmt = "gguf"
    else:
        quant = "BF16"
        fmt = "safetensors"
    return {
        "parent_model": "",
        "format": fmt,
        "family": family,
        "families": [family],
        "parameter_size": param_size,
        "quantization_level": quant,
    }


def _ollama_digest(m: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "id": m["id"],
            "upstream_model": m["upstream_model"],
            "backend": m["backend"],
            "max_model_len": m["max_model_len"],
            "enable_thinking": m.get("enable_thinking"),
            "supports_vision": m["supports_vision"],
            "supports_reasoning": m["supports_reasoning"],
        },
        sort_keys=True,
    ).encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _ollama_capabilities(m: dict[str, Any]) -> list[str]:
    if m["is_embedding"]:
        return ["embedding"]
    caps = ["completion", "tools"]
    if m["supports_vision"]:
        caps.append("vision")
    if m["supports_reasoning"]:
        caps.append("thinking")
    return caps


def _ollama_modified_at(m: dict[str, Any]) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(m.get("created") or time.time())))


async def _probe_backend(client: httpx.AsyncClient, name: str, base_url: str, node: str) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/models"
    t0 = time.perf_counter()
    try:
        r = await client.get(url, timeout=PROBE_TIMEOUT)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        if r.status_code != 200:
            return {"name": name, "node": node, "base_url": base_url, "up": False, "latency_ms": dt_ms, "error": f"HTTP {r.status_code}", "models": []}
        payload = r.json()
        items = payload.get("data") or []
        models = []
        for item in items:
            mid = item.get("id")
            if not mid:
                continue
            caps = _infer_caps(mid)
            max_len = int(item.get("max_model_len") or 131072)
            models.append(
                {
                    "id": mid,
                    "upstream_model": mid,
                    "backend": name,
                    "node": node,
                    "base_url": base_url.rstrip("/"),
                    "max_model_len": max_len,
                    "owned_by": item.get("owned_by") or node,
                    "created": int(item.get("created") or time.time()),
                    "is_alias": False,
                    "enable_thinking": None,
                    **caps,
                }
            )
        return {"name": name, "node": node, "base_url": base_url, "up": True, "latency_ms": dt_ms, "models": models}
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"name": name, "node": node, "base_url": base_url, "up": False, "latency_ms": dt_ms, "error": str(exc), "models": []}


async def _discover(force: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force and (now - _cache_state["ts"]) < CACHE_TTL and _cache_state["models"]:
        return _cache_state

    async with _cache_lock:
        now = time.time()
        if not force and (now - _cache_state["ts"]) < CACHE_TTL and _cache_state["models"]:
            return _cache_state

        async with httpx.AsyncClient() as probe_client:
            results = await asyncio.gather(
                *[_probe_backend(probe_client, n, u, node) for n, u, node in DEFAULT_BACKENDS]
            )

        models: list[dict[str, Any]] = []
        model_map: dict[str, dict[str, Any]] = {}
        replicas_map: dict[str, list[dict[str, Any]]] = {}
        primary: dict[str, Any] | None = None

        for b in results:
            for m in b["models"]:
                replicas_map.setdefault(m["id"], []).append(m)
                if m["id"] not in model_map:
                    model_map[m["id"]] = m
                    models.append(m)
                if primary is None and not m["is_embedding"]:
                    primary = m

        if primary is not None:
            for alias_id, think_val, reason_cap in [
                ("spark/auto", None, primary["supports_reasoning"]),
                ("spark/fast", False, False),
                ("spark/thinking", True, True),
            ]:
                alias_entry = {
                    **primary,
                    "id": alias_id,
                    "owned_by": f"spark-router ({primary['id']})",
                    "is_alias": True,
                    "enable_thinking": think_val,
                    "supports_reasoning": reason_cap,
                }
                model_map[alias_id] = alias_entry
                models.append(alias_entry)
                replicas_map[alias_id] = [
                    {**rep, "id": alias_id, "owned_by": f"spark-router ({rep['id']})", "is_alias": True, "enable_thinking": think_val, "supports_reasoning": reason_cap}
                    for rep in replicas_map.get(primary["id"], [primary])
                ]

        _cache_state["ts"] = time.time()
        _cache_state["backends"] = [{k: v for k, v in b.items() if k != "models"} for b in results]
        _cache_state["models"] = models
        _cache_state["model_map"] = model_map
        _cache_state["replicas_map"] = replicas_map
        _cache_state["primary"] = primary
        return _cache_state


def _pick_replica(state: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    replicas = state["replicas_map"].get(model_id)
    if not replicas:
        return state["model_map"].get(model_id)
    if len(replicas) == 1:
        return replicas[0]
    return replicas[next(_rr_counter) % len(replicas)]


@app.get("/health")
@app.get("/healthz")
@app.get("/status")
async def status(refresh: bool = False) -> dict[str, Any]:
    state = await _discover(force=refresh)
    return {
        "status": "ok" if state["primary"] else "degraded",
        "primary_model": state["primary"]["id"] if state["primary"] else None,
        "backends": state["backends"],
        "models": [
            {
                "id": m["id"],
                "upstream_model": m["upstream_model"],
                "backend": m["backend"],
                "node": m["node"],
                "max_model_len": m["max_model_len"],
                "is_alias": m["is_alias"],
                "replicas": len(state["replicas_map"].get(m["id"], [m])),
            }
            for m in state["models"]
        ],
    }


@app.get("/v1/models")
@app.get("/models")
async def list_models(refresh: bool = False) -> dict[str, Any]:
    state = await _discover(force=refresh)
    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "created": m["created"],
                "owned_by": m["owned_by"],
                "root": m["upstream_model"],
                "max_model_len": m["max_model_len"],
            }
            for m in state["models"]
        ],
    }


@app.get("/v1/model/info")
@app.get("/model/info")
async def litellm_model_info(refresh: bool = False) -> dict[str, Any]:
    state = await _discover(force=refresh)
    data = []
    for m in state["models"]:
        max_ctx = m["max_model_len"]
        max_out = min(32768, max(4096, max_ctx // 2))
        data.append(
            {
                "model_name": m["id"],
                "litellm_params": {
                    "model": f"openai/{m['upstream_model']}",
                    "api_base": m["base_url"],
                },
                "model_info": {
                    "id": m["id"],
                    "key": m["id"],
                    "litellm_provider": "openai",
                    "mode": "embedding" if m["is_embedding"] else "chat",
                    "max_tokens": max_out,
                    "max_input_tokens": max_ctx,
                    "max_output_tokens": max_out,
                    "supports_function_calling": not m["is_embedding"],
                    "supports_parallel_function_calling": not m["is_embedding"],
                    "supports_tool_choice": not m["is_embedding"],
                    "supports_vision": m["supports_vision"],
                    "supports_reasoning": m["supports_reasoning"],
                    "supports_response_schema": not m["is_embedding"],
                    "supports_system_messages": True,
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            }
        )
    return {"data": data}


@app.get("/api/version")
async def ollama_version() -> dict[str, str]:
    return {"version": "0.7.0-spark-router"}


@app.get("/api/tags")
async def ollama_tags(refresh: bool = False) -> dict[str, Any]:
    state = await _discover(force=refresh)
    items = []
    for m in state["models"]:
        items.append(
            {
                "name": m["id"],
                "model": m["id"],
                "modified_at": _ollama_modified_at(m),
                "size": 0,
                "digest": _ollama_digest(m),
                "details": _ollama_details(m),
            }
        )
    return {"models": items}


@app.post("/api/show")
async def ollama_show(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    req_model = str(body.get("model") or body.get("name") or "")
    state = await _discover(force=False)
    m = state["model_map"].get(req_model)
    if m is None and req_model:
        state = await _discover(force=True)
        m = state["model_map"].get(req_model)

    if m is None:
        return JSONResponse({"error": f"model '{req_model}' not found"}, status_code=404)

    details = _ollama_details(m)
    family = details["family"]
    return JSONResponse(
        {
            "modified_at": _ollama_modified_at(m),
            "details": details,
            "capabilities": _ollama_capabilities(m),
            "model_info": {
                "general.architecture": family,
                f"{family}.context_length": int(m["max_model_len"]),
            },
        }
    )


async def _proxy_post(endpoint_path: str, request: Request) -> Response:
    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes)
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    req_model = str(body.get("model") or "")
    state = await _discover(force=False)
    target = _pick_replica(state, req_model) if req_model else None
    if target is None and req_model:
        state = await _discover(force=True)
        target = _pick_replica(state, req_model)

    if target is None:
        strict = request.headers.get("x-strict-model", "").lower() == "true"
        if not strict and state["primary"] is not None:
            target = _pick_replica(state, state["primary"]["id"]) or state["primary"]
            logger.info("Model %r not live; routing to primary %r", req_model, target["id"])
        else:
            return JSONResponse(
                {"error": {"message": f"Model {req_model!r} not found on any active Spark backend", "type": "invalid_request_error"}},
                status_code=404,
            )

    body["model"] = target["upstream_model"]
    if endpoint_path in ("chat/completions", "completions") and target.get("enable_thinking") is not None:
        ctk = dict(body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = target["enable_thinking"]
        body["chat_template_kwargs"] = ctk

    upstream_url = f"{target['base_url']}/{endpoint_path.lstrip('/')}"
    fwd_headers = {"Content-Type": "application/json"}
    for h_name in ("authorization", "anthropic-version", "anthropic-beta"):
        if request.headers.get(h_name):
            fwd_headers[h_name] = request.headers[h_name]

    resp_headers = {
        "X-Spark-Backend": target["backend"],
        "X-Spark-Node": target["node"],
        "X-Spark-Routed-Model": target["upstream_model"],
    }
    client = _get_proxy_client()

    if body.get("stream"):
        req = client.build_request("POST", upstream_url, json=body, headers=fwd_headers)
        upstream_resp = await client.send(req, stream=True)
        if upstream_resp.status_code >= 400:
            err_body = await upstream_resp.aread()
            await upstream_resp.aclose()
            return Response(
                content=err_body,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers=resp_headers,
            )

        async def _stream_iter():
            try:
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            _stream_iter(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers=resp_headers,
        )

    r = await client.post(upstream_url, json=body, headers=fwd_headers)
    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type", "application/json"),
        headers=resp_headers,
    )


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request) -> Response:
    return await _proxy_post("chat/completions", request)


@app.post("/v1/completions")
@app.post("/completions")
async def completions(request: Request) -> Response:
    return await _proxy_post("completions", request)


@app.post("/v1/embeddings")
@app.post("/embeddings")
async def embeddings(request: Request) -> Response:
    return await _proxy_post("embeddings", request)


@app.post("/v1/responses")
@app.post("/responses")
async def responses(request: Request) -> Response:
    return await _proxy_post("responses", request)


@app.post("/v1/messages")
@app.post("/messages")
async def messages(request: Request) -> Response:
    return await _proxy_post("messages", request)


@app.post("/v1/messages/count_tokens")
@app.post("/messages/count_tokens")
async def messages_count_tokens(request: Request) -> Response:
    return await _proxy_post("messages/count_tokens", request)
