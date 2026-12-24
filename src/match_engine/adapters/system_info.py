"""Environment provenance adapter: read the current git commit SHA."""

import subprocess
from pathlib import Path


class SystemInfo:
    """Return the repository's current git SHA, or ``"unknown"`` if unavailable."""

    def __init__(self, *, working_dir: Path | None = None) -> None:
        self._working_dir = working_dir

    def git_sha(self) -> str:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self._working_dir,
                capture_output=True,
                text=True,
                check=False,
                timeout=5.0,
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        if completed.returncode != 0:
            return "unknown"
        sha = completed.stdout.strip()
        return sha if sha else "unknown"
