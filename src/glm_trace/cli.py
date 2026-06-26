from __future__ import annotations

import argparse
import sys

from .bootstrap import bootstrap_swepro
from .normalize import normalize_file
from .proxy import run_capture
from .report import write_report
from .simulator import POLICIES, simulate_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="glm-trace")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("swepro-bootstrap", help="Clone/install SWE-Bench Pro.")
    p.add_argument("--workdir", default="./third_party")
    p.add_argument("--repo-url", default="https://github.com/scaleapi/SWE-bench_Pro-os.git")
    p.add_argument("--no-install", action="store_true")

    p = sub.add_parser("capture-swepro", help="Run a bench command through an OpenAI logging proxy.")
    p.add_argument("--bench-cmd", required=True)
    p.add_argument("--upstream-base-url", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--proxy-host", default="127.0.0.1")
    p.add_argument("--proxy-port", type=int, default=38080)
    p.add_argument("--upstream-api-key")

    p = sub.add_parser("normalize", help="Normalize raw proxy or trajectory traces.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--format", choices=["auto", "proxy-jsonl", "swepro-traj"], default="auto")
    p.add_argument("--model-dir")
    p.add_argument("--page-size", type=int, default=1)

    p = sub.add_parser("simulate", help="Run KV storage admission simulation.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--policy", action="append", choices=list(POLICIES))
    p.add_argument("--bytes-per-token", default="auto")
    p.add_argument("--model-dir")
    p.add_argument(
        "--memory-cache-pages",
        type=int,
        default=None,
        help="Aggregate HBM/DRAM/host cache capacity in pages; omit for unlimited.",
    )

    p = sub.add_parser("report", help="Write JSON/CSV summaries and plots.")
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)

    args = parser.parse_args(argv)

    if args.command == "swepro-bootstrap":
        repo = bootstrap_swepro(args.workdir, args.repo_url, install=not args.no_install)
        print(repo)
        return 0

    if args.command == "capture-swepro":
        return run_capture(
            bench_cmd=args.bench_cmd,
            upstream_base_url=args.upstream_base_url,
            output_path=args.output,
            proxy_host=args.proxy_host,
            proxy_port=args.proxy_port,
            upstream_api_key=args.upstream_api_key,
        )

    if args.command == "normalize":
        count = normalize_file(
            input_path=args.input,
            output_path=args.output,
            input_format=args.format,
            model_dir=args.model_dir,
            page_size=args.page_size,
        )
        print(f"normalized_requests={count}")
        return 0

    if args.command == "simulate":
        result = simulate_file(
            input_path=args.input,
            output_path=args.output,
            policy_names=args.policy or POLICIES,
            bytes_per_token=args.bytes_per_token,
            model_dir=args.model_dir,
            memory_cache_pages=args.memory_cache_pages,
        )
        print(f"simulation_policies={len(result['runs'])}")
        return 0

    if args.command == "report":
        outputs = write_report(args.input, args.output_dir)
        for key, value in outputs.items():
            print(f"{key}={value}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
