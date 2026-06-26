from __future__ import annotations

from glm_trace.labeling import classify_message
from glm_trace.normalize import build_normalized_request, normalize_proxy_record
from glm_trace.tokenization import TraceTokenizer


def test_priority_positive_is_reusable():
    seg = classify_message("user", "debug log", explicit_priority=1)
    assert seg.label == "debug_log"
    assert seg.reusable is True

    seg = classify_message("system", "stable prompt", explicit_priority=0)
    assert seg.label == "system_prompt"
    assert seg.reusable is False


def test_mixed_page_is_ephemeral():
    tokenizer = TraceTokenizer()
    reusable = classify_message("system", "alpha beta", explicit_priority=1)
    ephemeral = classify_message("tool", "pytest failed", explicit_priority=0)

    row = build_normalized_request(
        request_id="r1",
        model=None,
        timestamp=None,
        latency_ms=None,
        ttft_ms=None,
        usage=None,
        segments=[reusable, ephemeral],
        tokenizer=tokenizer,
        page_size=3,
        raw_source="test",
    )

    assert row["prompt_tokens"] >= 4
    assert row["pages"][0]["reusable"] is False
    assert "system_prompt" in row["pages"][0]["labels"]
    assert "test_output" in row["pages"][0]["labels"]


def test_request_persistence_class_overrides_priority_for_storage():
    tokenizer = TraceTokenizer()
    raw = {
        "request": {
            "model": "m",
            "priority": 100,
            "persistence_class": "ephemeral",
            "messages": [{"role": "system", "content": "stable prompt"}],
        }
    }

    row = normalize_proxy_record(raw, tokenizer, page_size=1)

    assert row["segments"][0]["priority"] == 0
    assert all(page["reusable"] is False for page in row["pages"])
