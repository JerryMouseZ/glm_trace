from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

from .io_utils import read_jsonl, write_json
from .tokenization import estimate_bytes_per_token

Policy = Literal["all_storage", "reusable_only", "no_storage"]
POLICIES: tuple[Policy, ...] = ("all_storage", "reusable_only", "no_storage")


@dataclass
class WrittenPage:
    token_count: int
    write_index: int
    reused_tokens: int = 0


@dataclass
class PolicyStats:
    policy: Policy
    prompt_tokens: int = 0
    total_hit_tokens: int = 0
    total_hit_pages: int = 0
    memory_hit_tokens: int = 0
    memory_hit_pages: int = 0
    ssd_write_tokens: int = 0
    ssd_write_bytes: int = 0
    storage_hit_tokens: int = 0
    storage_hit_pages: int = 0
    storage_read_bytes: int = 0
    storage_write_ops: int = 0
    storage_read_ops: int = 0
    admitted_pages: int = 0
    skipped_pages: int = 0
    written_pages: dict[str, WrittenPage] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        wasted = sum(
            p.token_count for p in self.written_pages.values() if p.reused_tokens == 0
        )
        useful_ratio = (
            self.storage_hit_tokens / self.ssd_write_tokens
            if self.ssd_write_tokens
            else 0.0
        )
        hit_token_ratio = (
            self.storage_hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
        )
        total_hit_token_ratio = (
            self.total_hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
        )
        return {
            "policy": self.policy,
            "prompt_tokens": self.prompt_tokens,
            "total_hit_tokens": self.total_hit_tokens,
            "total_hit_pages": self.total_hit_pages,
            "total_hit_token_ratio": total_hit_token_ratio,
            "memory_hit_tokens": self.memory_hit_tokens,
            "memory_hit_pages": self.memory_hit_pages,
            "ssd_write_tokens": self.ssd_write_tokens,
            "ssd_write_bytes": self.ssd_write_bytes,
            "storage_write_ops": self.storage_write_ops,
            "storage_hit_tokens": self.storage_hit_tokens,
            "storage_hit_pages": self.storage_hit_pages,
            "storage_read_bytes": self.storage_read_bytes,
            "storage_read_ops": self.storage_read_ops,
            "wasted_write_tokens": wasted,
            "wasted_write_bytes": wasted * _bytes_per_token_from_total(self),
            "useful_write_ratio": useful_ratio,
            "storage_hit_token_ratio": hit_token_ratio,
            "admitted_pages": self.admitted_pages,
            "skipped_pages": self.skipped_pages,
            "unique_written_pages": len(self.written_pages),
        }


def simulate_file(
    input_path: str,
    output_path: str,
    policy_names: Iterable[str] = POLICIES,
    bytes_per_token: int | str = "auto",
    model_dir: Optional[str] = None,
    memory_cache_pages: Optional[int] = None,
) -> dict[str, Any]:
    requests = list(read_jsonl(input_path))
    bpt = resolve_bytes_per_token(bytes_per_token, model_dir)
    runs = [
        simulate_policy(requests, _policy(p), bpt, memory_cache_pages).to_json()
        for p in policy_names
    ]
    result = {
        "input": input_path,
        "request_count": len(requests),
        "bytes_per_token": bpt,
        "memory_cache_pages": (
            "unlimited" if memory_cache_pages is None else memory_cache_pages
        ),
        "trace_stats": trace_stats(requests),
        "runs": runs,
    }
    write_json(output_path, result)
    return result


def simulate_policy(
    requests: list[dict[str, Any]],
    policy: Policy,
    bytes_per_token: int,
    memory_cache_pages: Optional[int] = None,
) -> PolicyStats:
    if memory_cache_pages is not None and memory_cache_pages < 0:
        raise ValueError("memory_cache_pages must be non-negative or None")
    stats = PolicyStats(policy=policy)
    stored: set[str] = set()
    memory: OrderedDict[str, int] = OrderedDict()
    write_index = 0

    for req in requests:
        pages = list(req.get("pages") or [])
        stats.prompt_tokens += int(req.get("prompt_tokens") or 0)

        # Prefix cache reuse is longest-prefix based. Memory cache models HBM/DRAM/host
        # as one aggregate tier; storage is consulted only after memory misses.
        for page in pages:
            page_hash = str(page.get("page_hash"))
            tokens = int(page.get("token_count", 0))
            if _memory_contains(memory, page_hash):
                stats.total_hit_tokens += tokens
                stats.total_hit_pages += 1
                stats.memory_hit_tokens += tokens
                stats.memory_hit_pages += 1
                _memory_touch(memory, page_hash)
                continue

            if page_hash in stored:
                stats.total_hit_tokens += tokens
                stats.total_hit_pages += 1
                stats.storage_hit_tokens += tokens
                stats.storage_hit_pages += 1
                stats.storage_read_bytes += tokens * bytes_per_token
                stats.storage_read_ops += 1
                _memory_put(memory, page_hash, tokens, memory_cache_pages)
                if page_hash in stats.written_pages:
                    stats.written_pages[page_hash].reused_tokens += tokens
                continue

            break

        for page in pages:
            _memory_put(
                memory,
                str(page.get("page_hash")),
                int(page.get("token_count", 0)),
                memory_cache_pages,
            )

        for page in pages:
            if not should_admit(page, policy):
                stats.skipped_pages += 1
                continue
            stats.admitted_pages += 1
            page_hash = str(page.get("page_hash"))
            if page_hash in stored:
                continue
            tokens = int(page.get("token_count", 0))
            stored.add(page_hash)
            stats.ssd_write_tokens += tokens
            stats.ssd_write_bytes += tokens * bytes_per_token
            stats.storage_write_ops += 1
            stats.written_pages[page_hash] = WrittenPage(tokens, write_index)
            write_index += 1

    return stats


def _memory_contains(memory: OrderedDict[str, int], page_hash: str) -> bool:
    return page_hash in memory


def _memory_touch(memory: OrderedDict[str, int], page_hash: str) -> None:
    memory.move_to_end(page_hash)


def _memory_put(
    memory: OrderedDict[str, int],
    page_hash: str,
    tokens: int,
    capacity_pages: Optional[int],
) -> None:
    if capacity_pages == 0:
        return
    if page_hash in memory:
        memory.move_to_end(page_hash)
        return
    memory[page_hash] = tokens
    if capacity_pages is None:
        return
    while len(memory) > capacity_pages:
        memory.popitem(last=False)


def should_admit(page: dict[str, Any], policy: Policy) -> bool:
    if policy == "all_storage":
        return True
    if policy == "reusable_only":
        return bool(page.get("reusable"))
    if policy == "no_storage":
        return False
    raise ValueError(f"Unsupported policy: {policy}")


def trace_stats(requests: list[dict[str, Any]]) -> dict[str, Any]:
    total_pages = 0
    reusable_pages = 0
    prompt_tokens = 0
    for req in requests:
        prompt_tokens += int(req.get("prompt_tokens") or 0)
        for page in req.get("pages") or []:
            total_pages += 1
            reusable_pages += int(bool(page.get("reusable")))
    ephemeral_pages = total_pages - reusable_pages
    return {
        "prompt_tokens": prompt_tokens,
        "total_pages": total_pages,
        "reusable_pages": reusable_pages,
        "ephemeral_pages": ephemeral_pages,
        "ephemeral_page_ratio": ephemeral_pages / total_pages if total_pages else 0.0,
    }


def resolve_bytes_per_token(value: int | str, model_dir: Optional[str]) -> int:
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("bytes_per_token must be positive")
        return value
    if value != "auto":
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("bytes_per_token must be positive")
        return parsed
    estimated = estimate_bytes_per_token(model_dir)
    return estimated or 1


def _policy(name: str) -> Policy:
    if name not in POLICIES:
        raise ValueError(f"Unsupported policy {name}; choices: {', '.join(POLICIES)}")
    return name  # type: ignore[return-value]


def _bytes_per_token_from_total(stats: PolicyStats) -> int:
    if stats.ssd_write_tokens <= 0:
        return 0
    return max(1, stats.ssd_write_bytes // stats.ssd_write_tokens)
