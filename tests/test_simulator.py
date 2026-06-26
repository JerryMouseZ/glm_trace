from __future__ import annotations

from glm_trace.simulator import simulate_policy


def _req(request_id, pages):
    return {"request_id": request_id, "prompt_tokens": sum(p["token_count"] for p in pages), "pages": pages}


def _page(hash_, reusable=True, tokens=1):
    return {
        "page_hash": hash_,
        "reusable": reusable,
        "token_count": tokens,
        "labels": ["system_prompt"] if reusable else ["debug_log"],
    }


def test_reusable_only_reduces_writes_but_keeps_reusable_hits():
    trace = [
        _req("r1", [_page("a", True, 4), _page("b", True, 4), _page("x", False, 4)]),
        _req("r2", [_page("a", True, 4), _page("b", True, 4), _page("y", False, 4)]),
    ]

    all_storage = simulate_policy(
        trace, "all_storage", bytes_per_token=2, memory_cache_pages=0
    ).to_json()
    reusable_only = simulate_policy(
        trace, "reusable_only", bytes_per_token=2, memory_cache_pages=0
    ).to_json()

    assert reusable_only["ssd_write_tokens"] < all_storage["ssd_write_tokens"]
    assert reusable_only["total_hit_tokens"] == all_storage["total_hit_tokens"] == 8
    assert reusable_only["storage_hit_tokens"] == all_storage["storage_hit_tokens"] == 8
    assert reusable_only["wasted_write_tokens"] == 0
    assert all_storage["wasted_write_tokens"] == 8


def test_no_storage_has_no_hits_or_writes():
    trace = [
        _req("r1", [_page("a", True, 4)]),
        _req("r2", [_page("a", True, 4)]),
    ]

    no_storage = simulate_policy(trace, "no_storage", bytes_per_token=8).to_json()

    assert no_storage["ssd_write_tokens"] == 0
    assert no_storage["storage_hit_tokens"] == 0
    assert no_storage["useful_write_ratio"] == 0.0


def test_no_storage_counts_memory_cache_total_hits():
    trace = [
        _req("r1", [_page("a", True, 4)]),
        _req("r2", [_page("a", True, 4)]),
    ]

    no_storage = simulate_policy(trace, "no_storage", bytes_per_token=8).to_json()

    assert no_storage["ssd_write_tokens"] == 0
    assert no_storage["storage_hit_tokens"] == 0
    assert no_storage["total_hit_tokens"] == 4
    assert no_storage["total_hit_token_ratio"] == 0.5
