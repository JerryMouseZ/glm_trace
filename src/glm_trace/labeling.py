from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Optional

REUSABLE_LABELS = {"system_prompt", "main_agent", "repo_context"}
EPHEMERAL_LABELS = {"subagent_scratch", "debug_log", "failed_retry", "tool_output", "test_output"}


@dataclass(frozen=True)
class MessageSegment:
    role: str
    content: str
    label: str
    priority: int
    source: str

    @property
    def reusable(self) -> bool:
        return self.priority > 0

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


def classify_message(
    role: str,
    content: str,
    explicit_priority: Optional[int] = None,
    explicit_label: Optional[str] = None,
    source: str = "message",
) -> MessageSegment:
    role = role or "unknown"
    if explicit_label:
        label = explicit_label
    else:
        label = infer_label(role, content)

    if explicit_priority is not None:
        priority = int(explicit_priority)
    else:
        priority = 1 if label in REUSABLE_LABELS else 0

    return MessageSegment(
        role=role,
        content=content or "",
        label=label,
        priority=priority,
        source=source,
    )


def infer_label(role: str, content: str) -> str:
    role_l = (role or "").lower()
    text_l = (content or "").lower()

    if role_l == "system":
        return "system_prompt"
    if role_l in {"tool", "function"}:
        return _tool_label(text_l)

    if _looks_like_failed_retry(text_l):
        return "failed_retry"
    if _looks_like_test_output(text_l):
        return "test_output"
    if _looks_like_debug_log(text_l):
        return "debug_log"
    if "subagent" in text_l or "scratchpad" in text_l or "scratch" in text_l:
        return "subagent_scratch"
    if _looks_like_repo_context(text_l):
        return "repo_context"
    return "main_agent"


def _tool_label(text_l: str) -> str:
    if _looks_like_test_output(text_l):
        return "test_output"
    if _looks_like_debug_log(text_l):
        return "debug_log"
    if _looks_like_failed_retry(text_l):
        return "failed_retry"
    return "tool_output"


def _looks_like_repo_context(text_l: str) -> bool:
    patterns = [
        r"\brepository\b",
        r"\brepo\b",
        r"\bgit diff\b",
        r"\bfile tree\b",
        r"\bpath:\s*[\w./-]+",
        r"\bdef\s+\w+\(",
        r"\bclass\s+\w+",
        r"\bimport\s+\w+",
    ]
    return any(re.search(p, text_l) for p in patterns)


def _looks_like_test_output(text_l: str) -> bool:
    patterns = [
        "pytest",
        "unittest",
        "assertionerror",
        "failed tests",
        "test failed",
        "tests failed",
        "== failures ==",
    ]
    return any(p in text_l for p in patterns)


def _looks_like_debug_log(text_l: str) -> bool:
    patterns = ["traceback", "stack trace", "debug", "exception", "stderr", "stdout"]
    return any(p in text_l for p in patterns)


def _looks_like_failed_retry(text_l: str) -> bool:
    patterns = ["retry", "attempt failed", "failed attempt", "previous attempt", "try again"]
    return any(p in text_l for p in patterns)


def extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(extract_text(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(value)
