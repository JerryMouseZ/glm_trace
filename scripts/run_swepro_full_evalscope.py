#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from evalscope import TaskConfig, run_task


EFFECTIVELY_UNLIMITED_STEPS = 1_000_000


def main() -> int:
    args = parse_args()
    task_cfg = build_task_config(args)

    if args.dry_run:
        payload = task_cfg.model_dump(mode="json", exclude_none=True)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    run_task(task_cfg=task_cfg)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full SWE-bench Pro with EvalScope against an OpenAI-compatible endpoint."
    )
    parser.add_argument("--model", default=os.getenv("SGLANG_MODEL", "glm-4.7-flash"))
    parser.add_argument(
        "--api-url",
        default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1"),
        help="OpenAI-compatible base URL, not the /chat/completions endpoint.",
    )
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--work-dir", default="runs/swepro_full/evalscope")
    parser.add_argument("--dataset-dir", default=os.getenv("EVALSCOPE_DATASET_DIR", None))
    parser.add_argument("--dataset-hub", default=os.getenv("EVALSCOPE_DATASET_HUB", "modelscope"))
    parser.add_argument(
        "--limit",
        type=parse_limit,
        default=None,
        help="Optional smoke-test limit. Omit for the full SWE-bench Pro set.",
    )
    parser.add_argument("--eval-batch-size", type=int, default=int(os.getenv("SWEPRO_EVAL_BATCH_SIZE", "4")))
    parser.add_argument(
        "--judge-worker-num",
        type=int,
        default=None,
        help="Deprecated EvalScope alias; defaults to eval_batch_size for compatibility.",
    )

    parser.add_argument("--temperature", type=float, default=float(os.getenv("SWEPRO_TEMPERATURE", "1.0")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("SWEPRO_MAX_TOKENS", "32768")))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("SWEPRO_REQUEST_TIMEOUT", "1800")))
    parser.add_argument("--retries", type=int, default=int(os.getenv("SWEPRO_RETRIES", "5")))
    parser.add_argument("--retry-interval", type=int, default=int(os.getenv("SWEPRO_RETRY_INTERVAL", "10")))
    parser.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="thinking", action="store_false")
    parser.add_argument(
        "--persistence-class",
        choices=["reusable", "ephemeral"],
        default=os.getenv("SWEPRO_PERSISTENCE_CLASS") or None,
        help="Passed through to SGLang via generation_config.extra_body.",
    )
    parser.add_argument(
        "--extra-body-json",
        default=os.getenv("SWEPRO_EXTRA_BODY_JSON", None),
        help="Additional JSON object merged into generation_config.extra_body.",
    )

    parser.add_argument("--action-protocol", choices=["toolcall", "backticks"], default="toolcall")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("SWEPRO_MAX_STEPS", "0")),
        help=(
            "Per-instance agent step cap. 0 maps to a very large value because "
            "EvalScope requires a finite integer."
        ),
    )
    parser.add_argument("--command-timeout", type=float, default=float(os.getenv("SWEPRO_COMMAND_TIMEOUT", "60")))
    parser.add_argument("--eval-timeout", type=int, default=int(os.getenv("SWEPRO_EVAL_TIMEOUT", "3600")))
    parser.add_argument("--dockerhub-username", default=os.getenv("SWEPRO_DOCKERHUB_USERNAME", "jefzda"))
    parser.add_argument(
        "--swe-bench-pro-repo-path",
        default=os.getenv("SWEPRO_REPO_PATH", ""),
        help="Local scaleapi/SWE-bench_Pro-os clone. Empty lets EvalScope manage it.",
    )

    parser.add_argument("--sandbox-platform", default=os.getenv("SWEPRO_SANDBOX_PLATFORM", "linux/amd64"))
    parser.add_argument("--sandbox-memory-limit", default=os.getenv("SWEPRO_SANDBOX_MEMORY_LIMIT", None))
    parser.add_argument("--sandbox-cpu-limit", default=os.getenv("SWEPRO_SANDBOX_CPU_LIMIT", None))
    parser.add_argument("--sandbox-network", dest="sandbox_network", action="store_true", default=True)
    parser.add_argument("--no-sandbox-network", dest="sandbox_network", action="store_false")

    parser.add_argument("--seed", type=int, default=int(os.getenv("SWEPRO_SEED", "42")))
    parser.add_argument("--ignore-errors", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--analysis-report", action="store_true")
    parser.add_argument("--no-collect-perf", dest="collect_perf", action="store_false", default=True)
    parser.add_argument("--no-timestamp", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved TaskConfig and exit.")
    return parser.parse_args()


def parse_limit(value: str) -> int | float | None:
    normalized = value.strip().lower()
    if normalized in {"", "none", "null", "all", "full"}:
        return None
    if "." in normalized:
        return float(normalized)
    return int(normalized)


def build_task_config(args: argparse.Namespace) -> TaskConfig:
    extra_params: dict[str, Any] = {
        "swe_bench_pro_repo_path": args.swe_bench_pro_repo_path,
        "dockerhub_username": args.dockerhub_username,
        "action_protocol": args.action_protocol,
        "max_steps": args.max_steps if args.max_steps > 0 else EFFECTIVELY_UNLIMITED_STEPS,
        "command_timeout": args.command_timeout,
        "eval_timeout": args.eval_timeout,
    }

    generation_config: dict[str, Any] = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "retries": args.retries,
        "retry_interval": args.retry_interval,
    }
    if args.thinking:
        generation_config["chat_template_kwargs"] = {"thinking": True}

    extra_body = parse_json_object(args.extra_body_json, "--extra-body-json")
    if args.persistence_class:
        extra_body["persistence_class"] = args.persistence_class
    if extra_body:
        generation_config["extra_body"] = extra_body

    sandbox_default_config: dict[str, Any] = {
        "platform": args.sandbox_platform,
        "network_enabled": args.sandbox_network,
    }
    if args.sandbox_memory_limit:
        sandbox_default_config["memory_limit"] = args.sandbox_memory_limit
    if args.sandbox_cpu_limit:
        sandbox_default_config["cpu_limit"] = args.sandbox_cpu_limit

    kwargs: dict[str, Any] = {
        "model": args.model,
        "api_url": args.api_url,
        "api_key": args.api_key,
        "eval_type": "openai_api",
        "datasets": ["swe_bench_pro"],
        "dataset_args": {"swe_bench_pro": {"extra_params": extra_params}},
        "eval_batch_size": args.eval_batch_size,
        "judge_worker_num": args.judge_worker_num or args.eval_batch_size,
        "limit": args.limit,
        "generation_config": generation_config,
        "work_dir": args.work_dir,
        "no_timestamp": args.no_timestamp,
        "ignore_errors": args.ignore_errors,
        "debug": args.debug,
        "seed": args.seed,
        "analysis_report": args.analysis_report,
        "collect_perf": args.collect_perf,
        "sandbox": {
            "enabled": True,
            "engine": "docker",
            "default_config": sandbox_default_config,
        },
    }
    if args.dataset_dir is not None:
        kwargs["dataset_dir"] = args.dataset_dir
    if args.dataset_hub:
        kwargs["dataset_hub"] = args.dataset_hub

    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    return TaskConfig(**kwargs)


def parse_json_object(raw: str | None, flag_name: str) -> dict[str, Any]:
    if raw is None or raw.strip() == "":
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{flag_name} must be a JSON object")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
