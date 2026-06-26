from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from .io_utils import read_json, read_jsonl, write_jsonl
from .labeling import MessageSegment, classify_message, extract_text
from .tokenization import TraceTokenizer, rolling_page_hash


def normalize_file(
    input_path: str,
    output_path: str,
    input_format: str,
    model_dir: Optional[str] = None,
    page_size: int = 1,
) -> int:
    tokenizer = TraceTokenizer(model_dir)
    rows = list(_iter_normalized(input_path, input_format, tokenizer, page_size))
    write_jsonl(output_path, rows)
    return len(rows)


def _iter_normalized(
    input_path: str,
    input_format: str,
    tokenizer: TraceTokenizer,
    page_size: int,
) -> Iterator[dict[str, Any]]:
    if page_size <= 0:
        raise ValueError("--page-size must be positive")
    if input_format == "proxy-jsonl":
        for raw in read_jsonl(input_path):
            yield normalize_proxy_record(raw, tokenizer, page_size)
    elif input_format == "swepro-traj":
        for record in load_trajectory_records(input_path):
            yield normalize_trajectory_record(record, tokenizer, page_size)
    elif input_format == "auto":
        suffix = Path(input_path).suffix.lower()
        if suffix == ".jsonl":
            for raw in read_jsonl(input_path):
                if "request" in raw:
                    yield normalize_proxy_record(raw, tokenizer, page_size)
                else:
                    yield normalize_trajectory_record(raw, tokenizer, page_size)
        else:
            for record in load_trajectory_records(input_path):
                yield normalize_trajectory_record(record, tokenizer, page_size)
    else:
        raise ValueError(f"Unsupported input format: {input_format}")


def normalize_proxy_record(
    raw: dict[str, Any],
    tokenizer: TraceTokenizer,
    page_size: int,
) -> dict[str, Any]:
    request = raw.get("request") or raw
    messages = request.get("messages") or []
    request_priority = _storage_priority(
        request.get("persistence_class"), _as_optional_int(request.get("priority"))
    )
    segments = [
        classify_message(
            role=str(m.get("role", "unknown")),
            content=extract_text(m.get("content")),
            explicit_priority=_storage_priority(
                m.get("persistence_class"),
                _as_optional_int(m.get("priority", request_priority)),
            ),
            explicit_label=m.get("label"),
            source="proxy.messages",
        )
        for m in messages
        if isinstance(m, dict)
    ]
    if not segments and "prompt" in request:
        segments = [
            classify_message(
                role="user",
                content=extract_text(request.get("prompt")),
                explicit_priority=request_priority,
                source="proxy.prompt",
            )
        ]

    request_id = (
        raw.get("request_id")
        or request.get("request_id")
        or request.get("rid")
        or raw.get("id")
        or _stable_id(raw)
    )
    return build_normalized_request(
        request_id=str(request_id),
        model=request.get("model"),
        timestamp=raw.get("timestamp_start") or raw.get("timestamp"),
        latency_ms=raw.get("latency_ms"),
        ttft_ms=raw.get("ttft_ms"),
        usage=raw.get("usage") or (raw.get("response") or {}).get("usage"),
        segments=segments,
        tokenizer=tokenizer,
        page_size=page_size,
        raw_source=raw.get("source", "proxy"),
    )


def normalize_trajectory_record(
    record: dict[str, Any],
    tokenizer: TraceTokenizer,
    page_size: int,
) -> dict[str, Any]:
    messages = _extract_trajectory_messages(record)
    segments = [
        classify_message(
            role=role,
            content=content,
            explicit_priority=_as_optional_int(priority),
            explicit_label=label,
            source=source,
        )
        for role, content, priority, label, source in messages
    ]
    request_id = str(
        record.get("request_id")
        or record.get("instance_id")
        or record.get("id")
        or _stable_id(record)
    )
    return build_normalized_request(
        request_id=request_id,
        model=record.get("model"),
        timestamp=record.get("timestamp"),
        latency_ms=record.get("latency_ms"),
        ttft_ms=record.get("ttft_ms"),
        usage=record.get("usage"),
        segments=segments,
        tokenizer=tokenizer,
        page_size=page_size,
        raw_source=record.get("source", "swepro-traj"),
    )


def build_normalized_request(
    request_id: str,
    model: Optional[str],
    timestamp: Any,
    latency_ms: Any,
    ttft_ms: Any,
    usage: Any,
    segments: list[MessageSegment],
    tokenizer: TraceTokenizer,
    page_size: int,
    raw_source: str,
) -> dict[str, Any]:
    token_ids: list[int] = []
    token_reusable: list[bool] = []
    segment_rows: list[dict[str, Any]] = []
    for index, seg in enumerate(segments):
        start = len(token_ids)
        seg_tokens = tokenizer.encode(seg.content)
        token_ids.extend(seg_tokens)
        token_reusable.extend([seg.reusable] * len(seg_tokens))
        end = len(token_ids)
        segment_rows.append(
            {
                "segment_id": f"{request_id}:{index}",
                "role": seg.role,
                "label": seg.label,
                "priority": seg.priority,
                "token_start": start,
                "token_end": end,
                "token_count": end - start,
                "content_hash": seg.content_hash,
                "source": seg.source,
            }
        )

    pages = build_pages(token_ids, token_reusable, segment_rows, page_size)
    usage_stats = _usage_stats(usage)
    return {
        "request_id": request_id,
        "turn_index": None,
        "timestamp": timestamp,
        "model": model,
        "prompt_tokens": len(token_ids),
        **usage_stats,
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "usage": usage,
        "tokenizer_backend": tokenizer.backend,
        "page_size": page_size,
        "raw_source": raw_source,
        "segments": segment_rows,
        "pages": pages,
    }


def _usage_stats(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return {
            "reported_prompt_tokens": None,
            "reported_cached_tokens": None,
            "reported_cache_hit_ratio": None,
        }
    prompt_tokens = _as_optional_int(usage.get("prompt_tokens"))
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = None
    if isinstance(details, dict):
        cached_tokens = _as_optional_int(details.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _as_optional_int(usage.get("cached_tokens"))
    hit_ratio = (
        cached_tokens / prompt_tokens
        if prompt_tokens and cached_tokens is not None
        else None
    )
    return {
        "reported_prompt_tokens": prompt_tokens,
        "reported_cached_tokens": cached_tokens,
        "reported_cache_hit_ratio": hit_ratio,
    }


def build_pages(
    token_ids: list[int],
    token_reusable: list[bool],
    segments: list[dict[str, Any]],
    page_size: int,
) -> list[dict[str, Any]]:
    pages = []
    previous = "0" * 64
    for page_index, start in enumerate(range(0, len(token_ids), page_size)):
        end = min(start + page_size, len(token_ids))
        page_tokens = token_ids[start:end]
        page_reusable = all(token_reusable[start:end]) if page_tokens else False
        labels = sorted(
            {
                str(seg["label"])
                for seg in segments
                if int(seg["token_start"]) < end and int(seg["token_end"]) > start
            }
        )
        previous = rolling_page_hash(previous, page_tokens)
        pages.append(
            {
                "page_index": page_index,
                "token_start": start,
                "token_end": end,
                "token_count": end - start,
                "page_hash": previous,
                "reusable": page_reusable,
                "labels": labels,
            }
        )
    return pages


def load_trajectory_records(path: str) -> Iterator[dict[str, Any]]:
    p = Path(path)
    if p.is_dir():
        files = sorted(
            [*p.rglob("*.traj"), *p.rglob("*.json"), *p.rglob("*.jsonl")]
        )
        for file in files:
            yield from load_trajectory_records(str(file))
        return
    if p.suffix.lower() == ".jsonl":
        yield from read_jsonl(p)
        return
    obj = read_json(p)
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item
        return
    if isinstance(obj, dict):
        yield obj
        return
    raise ValueError(f"Unsupported trajectory payload in {path}")


def _extract_trajectory_messages(
    record: dict[str, Any],
) -> list[tuple[str, str, Optional[int], Optional[str], str]]:
    candidates = (
        record.get("messages")
        or record.get("trajectory")
        or record.get("history")
        or record.get("steps")
        or record.get("actions")
        or []
    )
    out: list[tuple[str, str, Optional[int], Optional[str], str]] = []
    if isinstance(candidates, dict):
        candidates = candidates.get("messages") or candidates.get("steps") or []
    if not isinstance(candidates, list):
        candidates = []

    for item in candidates:
        if not isinstance(item, dict):
            out.append(("unknown", str(item), None, None, "trajectory.scalar"))
            continue
        role = str(item.get("role") or item.get("agent") or item.get("type") or "unknown")
        content = extract_text(
            item.get("content")
            if "content" in item
            else item.get("message")
            if "message" in item
            else item.get("observation")
            if "observation" in item
            else item.get("thought")
            if "thought" in item
            else item.get("action")
            if "action" in item
            else item
        )
        out.append(
            (
                role,
                content,
                _storage_priority(
                    item.get("persistence_class"), _as_optional_int(item.get("priority"))
                ),
                item.get("label"),
                "trajectory",
            )
        )

    if not out:
        for key in ("problem_statement", "patch", "repo_context"):
            if key in record:
                label = "repo_context" if key == "repo_context" else None
                out.append(("user", extract_text(record[key]), None, label, f"record.{key}"))
    return out


def _storage_priority(
    persistence_class: Any, fallback_priority: Optional[int]
) -> Optional[int]:
    if persistence_class is None:
        return fallback_priority
    value = str(persistence_class).lower()
    if value == "reusable":
        return 1
    if value == "ephemeral":
        return 0
    return fallback_priority


def _as_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _stable_id(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
