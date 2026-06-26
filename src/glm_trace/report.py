from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .io_utils import read_json, write_json


def write_report(input_path: str, output_dir: str) -> dict[str, Any]:
    data = read_json(input_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "summary.json"
    csv_path = out / "summary.csv"
    write_json(summary_path, data)
    _write_csv(csv_path, data.get("runs") or [])
    _write_plots(out, data)
    return {
        "summary_json": str(summary_path),
        "summary_csv": str(csv_path),
        "plots": [
            str(out / "ssd_write_bytes_vs_ephemeral_pressure.png"),
            str(out / "total_hit_ratio_by_policy.png"),
        ],
    }


def _write_csv(path: Path, runs: list[dict[str, Any]]) -> None:
    fields = [
        "policy",
        "prompt_tokens",
        "total_hit_tokens",
        "total_hit_token_ratio",
        "ssd_write_tokens",
        "ssd_write_bytes",
        "storage_write_ops",
        "storage_hit_tokens",
        "storage_read_bytes",
        "wasted_write_tokens",
        "wasted_write_bytes",
        "useful_write_ratio",
        "storage_hit_token_ratio",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in runs:
            writer.writerow({field: row.get(field) for field in fields})


def _write_plots(out: Path, data: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = data.get("runs") or []
    policies = [r["policy"] for r in runs]
    write_bytes = [r.get("ssd_write_bytes", 0) for r in runs]
    hit_ratio = [r.get("total_hit_token_ratio", 0.0) for r in runs]
    eph_ratio = float((data.get("trace_stats") or {}).get("ephemeral_page_ratio", 0.0))

    plt.figure(figsize=(7, 4))
    plt.scatter([eph_ratio] * len(runs), write_bytes)
    for x, y, label in zip([eph_ratio] * len(runs), write_bytes, policies):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(6, 4))
    plt.xlabel("ephemeral page ratio")
    plt.ylabel("SSD write bytes")
    plt.title("SSD write bytes vs ephemeral pressure")
    plt.tight_layout()
    plt.savefig(out / "ssd_write_bytes_vs_ephemeral_pressure.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(policies, hit_ratio)
    plt.ylabel("total_hit_tokens / prompt_tokens")
    plt.title("Total cache hit ratio by policy")
    plt.tight_layout()
    plt.savefig(out / "total_hit_ratio_by_policy.png")
    plt.close()
