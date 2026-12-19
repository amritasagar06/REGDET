"""A manifest records what produced a result: code version, model, prompt, data, settings."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from .evaluation.regression import PredictionSet


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_state() -> str:
    """Short commit hash; '-dirty' is added when files have uncommitted changes."""
    commit = _git("rev-parse", "--short", "HEAD")
    if not commit:
        return "unknown"
    return commit + ("-dirty" if _git("status", "--porcelain") else "")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_manifest(config: dict, result: PredictionSet, prompt_version: str) -> dict:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_state(),
        "run_id": result.run_id,
        "model": config["model"],
        "prompt_version": prompt_version,
        "prompt_sha256": sha256_file(config["prompt"]),
        "dataset_sha256": sha256_file(config["data"]),
        "labels_sha256": sha256_file(config["labels"]),
        "example_set_fingerprint": result.dataset_fingerprint,
        "n_examples": len(result.ids),
        "config": config,
    }


def write_manifest(path: str | Path, manifest: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
