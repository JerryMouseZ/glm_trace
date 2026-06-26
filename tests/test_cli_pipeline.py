from __future__ import annotations

import json
from pathlib import Path

from glm_trace.cli import main


def test_normalize_simulate_report_pipeline(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        json.dumps(
            {
                "request_id": "r1",
                "request": {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": "stable prompt", "priority": 1},
                        {"role": "tool", "content": "pytest failed", "priority": 0},
                    ],
                },
                "response": {"usage": {"prompt_tokens": 4}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    normalized = tmp_path / "normalized.jsonl"
    simulation = tmp_path / "simulation.json"
    report_dir = tmp_path / "report"

    assert (
        main(
            [
                "normalize",
                "--input",
                str(raw),
                "--output",
                str(normalized),
                "--format",
                "proxy-jsonl",
                "--page-size",
                "2",
            ]
        )
        == 0
    )
    assert main(["simulate", "--input", str(normalized), "--output", str(simulation)]) == 0
    assert main(["report", "--input", str(simulation), "--output-dir", str(report_dir)]) == 0

    assert (report_dir / "summary.json").exists()
    assert (report_dir / "summary.csv").exists()
    assert (report_dir / "ssd_write_bytes_vs_ephemeral_pressure.png").exists()
    assert (report_dir / "total_hit_ratio_by_policy.png").exists()
