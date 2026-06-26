from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


SWE_BENCH_PRO_REPO = "https://github.com/scaleapi/SWE-bench_Pro-os.git"


def bootstrap_swepro(
    workdir: str,
    repo_url: str = SWE_BENCH_PRO_REPO,
    install: bool = True,
) -> Path:
    root = Path(workdir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    repo_dir = root / "SWE-bench_Pro-os"

    if repo_dir.exists():
        _run(["git", "-C", str(repo_dir), "pull", "--ff-only"])
    else:
        _run(["git", "clone", repo_url, str(repo_dir)])

    _run(["git", "-C", str(repo_dir), "submodule", "update", "--init", "--recursive"])

    if install:
        req = repo_dir / "requirements.txt"
        if req.exists():
            _run(["python", "-m", "pip", "install", "-r", str(req)])
        setup = repo_dir / "setup.py"
        pyproject = repo_dir / "pyproject.toml"
        if setup.exists() or pyproject.exists():
            _run(["python", "-m", "pip", "install", "-e", str(repo_dir)])

    return repo_dir


def _run(cmd: list[str], cwd: Optional[str] = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)
