from __future__ import annotations

import subprocess
import sys
from pathlib import Path


class TaskLauncher:
    """Thin launcher around the pipeline CLI."""

    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir).expanduser()

    def launch_sync(
        self,
        video_path: str,
        config_path: str | None = None,
        annotation_path: str | None = None,
    ) -> str:
        repo_root = Path(__file__).resolve().parents[4]
        script = repo_root / "scripts" / "run_pipeline.py"
        config = Path(config_path).expanduser() if config_path else repo_root / "configs" / "pipelines" / "baseline_fake.yaml"
        if not script.exists() or not config.exists():
            raise RuntimeError(f"Pipeline CLI or config is missing: {script}, {config}")

        command = [
            sys.executable,
            str(script),
            "--video",
            video_path,
            "--config",
            str(config),
            "--runs-dir",
            str(self.runs_dir),
        ]
        if annotation_path:
            command.extend(["--annotation", annotation_path])

        result = subprocess.run(
            command,
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Pipeline failed")
        run_dir = Path(result.stdout.strip().splitlines()[-1])
        return run_dir.name
