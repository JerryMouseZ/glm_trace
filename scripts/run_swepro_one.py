#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.models import get_model
from minisweagent.run.extra.swebench import get_sb_environment
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import logger


def main() -> int:
    args = parse_args()
    row = load_swepro_row(args.dataset, args.split, args.instance, args.instance_index)
    instance = to_minisweagent_instance(row, args.dockerhub_username)

    config_path = get_config_path(args.config)
    config = yaml.safe_load(Path(config_path).read_text())
    configure_local_model(config, args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output.with_suffix(".instance.json")
    metadata_path.write_text(json.dumps(instance, ensure_ascii=False, indent=2), encoding="utf-8")

    agent = None
    exit_status = None
    result = None
    extra_info: dict[str, Any] | None = None
    try:
        env = get_sb_environment(config, instance)
        agent = DefaultAgent(get_model(config=config.get("model", {})), env, **config.get("agent", {}))
        exit_status, result = agent.run(instance["problem_statement"])
    except Exception as exc:
        logger.error("Error processing instance %s: %s", instance["instance_id"], exc, exc_info=True)
        exit_status, result = type(exc).__name__, str(exc)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        save_traj(
            agent,
            output,
            exit_status=exit_status,
            result=result,
            extra_info=extra_info,
            instance_id=instance["instance_id"],
        )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one SWE-bench Pro instance with mini-swe-agent.")
    parser.add_argument("--dataset", default="ScaleAI/SWE-bench_Pro")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance", help="Exact SWE-Pro instance_id to run.")
    parser.add_argument("--instance-index", type=int, default=0)
    parser.add_argument("--dockerhub-username", default="jefzda")
    parser.add_argument(
        "--config",
        default=str(builtin_config_dir / "extra" / "swebench.yaml"),
        help="mini-swe-agent config path.",
    )
    parser.add_argument("--output", default="runs/swepro_one/swepro_one.traj.json")
    parser.add_argument("--model", default="glm-4.7-flash")
    parser.add_argument("--api-base", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "dummy"))
    parser.add_argument("--step-limit", type=int, default=0)
    parser.add_argument("--repo-cwd", default="/app")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--env-timeout", type=int, default=90)
    parser.add_argument("--pull-timeout", type=int, default=900)
    return parser.parse_args()


def load_swepro_row(dataset: str, split: str, instance_id: str | None, instance_index: int) -> dict[str, Any]:
    ds = load_dataset(dataset, split=split)
    if instance_id:
        for row in ds:
            if row["instance_id"] == instance_id:
                return dict(row)
        raise ValueError(f"Instance not found: {instance_id}")
    return dict(ds[instance_index])


def to_minisweagent_instance(row: dict[str, Any], dockerhub_username: str) -> dict[str, Any]:
    problem_statement = row["problem_statement"]
    requirements = row.get("requirements") or ""
    interface = row.get("interface") or ""
    full_statement = f"{problem_statement}\n\nRequirements:\n{requirements}\n\nNew interfaces introduced:\n{interface}"
    return {
        "image_name": f"{dockerhub_username}/sweap-images:{row['dockerhub_tag']}",
        "problem_statement": full_statement,
        "instance_id": row["instance_id"],
        "base_commit": row["base_commit"],
        "repo_name": "app",
        "repo": row.get("repo"),
        "dockerhub_tag": row["dockerhub_tag"],
    }


def configure_local_model(config: dict[str, Any], args: argparse.Namespace) -> None:
    model = config.setdefault("model", {})
    model["model_name"] = args.model
    model["cost_tracking"] = "ignore_errors"
    model["model_kwargs"] = {
        **model.get("model_kwargs", {}),
        "custom_llm_provider": "openai",
        "api_base": args.api_base,
        "api_key": args.api_key,
        "drop_params": True,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    agent = config.setdefault("agent", {})
    agent["step_limit"] = args.step_limit
    agent["cost_limit"] = 0
    for key, value in list(agent.items()):
        if isinstance(value, str):
            agent[key] = value.replace("/testbed", args.repo_cwd)

    environment = config.setdefault("environment", {})
    environment["environment_class"] = "docker"
    environment["cwd"] = args.repo_cwd
    environment["timeout"] = args.env_timeout
    environment["pull_timeout"] = args.pull_timeout
    environment["run_args"] = ["--rm", "--entrypoint", ""]


if __name__ == "__main__":
    raise SystemExit(main())
