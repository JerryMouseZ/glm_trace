from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional


class TraceTokenizer:
    """Small wrapper around a HF tokenizer with a deterministic fallback."""

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir
        self.backend = "fallback"
        self._tokenizer = None
        if model_dir:
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                self.backend = "transformers"
            except Exception:
                self._tokenizer = None
                self.backend = "fallback"

    def encode(self, text: str) -> list[int]:
        if self._tokenizer is not None:
            return list(self._tokenizer.encode(text, add_special_tokens=False))
        return [_stable_token_id(tok) for tok in _fallback_split(text)]

    def count(self, text: str) -> int:
        return len(self.encode(text))


def _fallback_split(text: str) -> list[str]:
    if not text:
        return []
    # Keep code-ish punctuation as separate stable tokens.
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def _stable_token_id(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def estimate_bytes_per_token(model_dir: Optional[str]) -> Optional[int]:
    """Best-effort KV byte estimate per token from a Hugging Face config."""

    if not model_dir:
        return None
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists():
        return None

    try:
        cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    hidden_size = _first_int(cfg, "hidden_size", "n_embd")
    num_layers = _first_int(cfg, "num_hidden_layers", "n_layer")
    num_heads = _first_int(cfg, "num_attention_heads", "n_head")
    num_kv_heads = _first_int(
        cfg,
        "num_key_value_heads",
        "multi_query_group_num",
        "num_kv_heads",
    )
    head_dim = _first_int(cfg, "head_dim", "kv_channels")
    dtype_bytes = _dtype_bytes(str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"))

    if head_dim is None and hidden_size and num_heads:
        head_dim = hidden_size // num_heads
    if num_kv_heads is None:
        num_kv_heads = num_heads
    if not (num_layers and num_kv_heads and head_dim):
        return None
    return int(2 * num_layers * num_kv_heads * head_dim * dtype_bytes)


def _first_int(cfg: dict[str, Any], *keys: str) -> Optional[int]:
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _dtype_bytes(dtype: str) -> int:
    dtype = dtype.lower()
    if "float32" in dtype or dtype == "fp32":
        return 4
    if "float8" in dtype or "fp8" in dtype or "int8" in dtype:
        return 1
    return 2


def rolling_page_hash(previous_hash: str, page_token_ids: Iterable[int]) -> str:
    h = hashlib.sha256()
    h.update(previous_hash.encode("ascii"))
    for tok in page_token_ids:
        h.update(int(tok).to_bytes(16, "big", signed=False))
    return h.hexdigest()
