from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


class TraceLogger:
    def __init__(self, output_path: str):
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def make_app(
    upstream_base_url: str,
    output_path: str,
    upstream_api_key: Optional[str] = None,
) -> FastAPI:
    app = FastAPI()
    logger = TraceLogger(output_path)
    upstream_base_url = upstream_base_url.rstrip("/")

    @app.get("/__glm_trace_health__")
    async def health():
        return {"ok": True}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def forward(path: str, request: Request):
        upstream_path = path
        if upstream_base_url.endswith("/v1") and upstream_path.startswith("v1/"):
            upstream_path = upstream_path[len("v1/") :]
        target = f"{upstream_base_url}/{upstream_path}"
        body = await request.body()
        req_json = _decode_json(body)
        headers = _forward_headers(request.headers, upstream_api_key)
        start = time.perf_counter()
        timestamp_start = datetime.now(timezone.utc).isoformat()

        async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
            upstream_req = client.build_request(
                request.method,
                target,
                headers=headers,
                content=body,
                params=request.query_params,
            )
            upstream_resp = await client.send(upstream_req, stream=True)
            content_type = upstream_resp.headers.get("content-type", "")

            if _is_streaming_request(req_json, content_type):
                return StreamingResponse(
                    _stream_and_log(
                        upstream_resp,
                        logger,
                        req_json,
                        request,
                        start,
                        timestamp_start,
                    ),
                    status_code=upstream_resp.status_code,
                    media_type=content_type or "text/event-stream",
                )

            data = await upstream_resp.aread()
            latency_ms = (time.perf_counter() - start) * 1000
            resp_json = _decode_json(data)
            _log_exchange(
                logger=logger,
                request=request,
                req_json=req_json,
                response_json=resp_json,
                status_code=upstream_resp.status_code,
                timestamp_start=timestamp_start,
                latency_ms=latency_ms,
                ttft_ms=None,
                streaming=False,
            )
            return Response(
                content=data,
                status_code=upstream_resp.status_code,
                media_type=content_type or None,
            )

    return app


async def _stream_and_log(
    upstream_resp: httpx.Response,
    logger: TraceLogger,
    req_json: Any,
    request: Request,
    start: float,
    timestamp_start: str,
):
    chunks: list[str] = []
    ttft_ms = None
    try:
        async for chunk in upstream_resp.aiter_bytes():
            if ttft_ms is None and chunk:
                ttft_ms = (time.perf_counter() - start) * 1000
            text = chunk.decode("utf-8", errors="replace")
            chunks.append(text)
            yield chunk
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        _log_exchange(
            logger=logger,
            request=request,
            req_json=req_json,
            response_json={"stream_chunks": chunks[-50:]},
            status_code=upstream_resp.status_code,
            timestamp_start=timestamp_start,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            streaming=True,
        )
        await upstream_resp.aclose()


def run_capture(
    bench_cmd: str,
    upstream_base_url: str,
    output_path: str,
    proxy_host: str = "127.0.0.1",
    proxy_port: int = 38080,
    upstream_api_key: Optional[str] = None,
) -> int:
    app = make_app(upstream_base_url, output_path, upstream_api_key)
    config = uvicorn.Config(
        app,
        host=proxy_host,
        port=proxy_port,
        log_level="warning",
        lifespan="off",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_for_server(proxy_host, proxy_port)

    env = os.environ.copy()
    base = f"http://{proxy_host}:{proxy_port}/v1"
    env["OPENAI_BASE_URL"] = base
    env["OPENAI_API_BASE"] = base
    env["OPENAI_API_BASE_URL"] = base
    env.setdefault("OPENAI_API_KEY", "glm-trace-proxy")
    env["NO_PROXY"] = _with_localhost_no_proxy(env.get("NO_PROXY") or env.get("no_proxy"))
    env["no_proxy"] = env["NO_PROXY"]

    try:
        completed = subprocess.run(bench_cmd, shell=True, env=env)
        return completed.returncode
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _wait_for_server(host: str, port: int) -> None:
    deadline = time.time() + 15
    url = f"http://{host}:{port}/__glm_trace_health__"
    while time.time() < deadline:
        try:
            httpx.get(url, timeout=0.5, trust_env=False)
            return
        except Exception:
            time.sleep(0.1)
    # Uvicorn may return 404 for health, which still proves readiness through httpx.
    raise RuntimeError(f"Proxy did not start on {host}:{port}")


def _with_localhost_no_proxy(value: Optional[str]) -> str:
    entries = [part.strip() for part in (value or "").split(",") if part.strip()]
    for required in ("127.0.0.1", "localhost"):
        if required not in entries:
            entries.append(required)
    return ",".join(entries)


def _forward_headers(headers, upstream_api_key: Optional[str]) -> dict[str, str]:
    blocked = {"host", "content-length"}
    out = {k: v for k, v in headers.items() if k.lower() not in blocked}
    if upstream_api_key:
        out["authorization"] = f"Bearer {upstream_api_key}"
    return out


def _decode_json(body: bytes) -> Any:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None


def _is_streaming_request(req_json: Any, content_type: str) -> bool:
    return (
        isinstance(req_json, dict)
        and bool(req_json.get("stream"))
        or "text/event-stream" in (content_type or "")
    )


def _log_exchange(
    logger: TraceLogger,
    request: Request,
    req_json: Any,
    response_json: Any,
    status_code: int,
    timestamp_start: str,
    latency_ms: float,
    ttft_ms: Optional[float],
    streaming: bool,
) -> None:
    row = {
        "source": "openai-proxy",
        "request_id": _request_id(req_json),
        "path": str(request.url.path),
        "method": request.method,
        "timestamp_start": timestamp_start,
        "timestamp_end": datetime.now(timezone.utc).isoformat(),
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "streaming": streaming,
        "status_code": status_code,
        "request": req_json,
        "response": response_json,
        "usage": response_json.get("usage") if isinstance(response_json, dict) else None,
    }
    logger.append(row)


def _request_id(req_json: Any) -> str:
    if isinstance(req_json, dict):
        for key in ("request_id", "rid", "id"):
            if req_json.get(key):
                return str(req_json[key])
    return f"req_{int(time.time() * 1000000)}"
