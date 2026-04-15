from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def project_root() -> Path:
    """Return the repository root based on the current file location."""
    return Path(__file__).resolve().parents[1]


def resolve_path(path_like: str | Path) -> Path:
    """Resolve relative paths from the repository root."""
    path = Path(path_like)
    return path if path.is_absolute() else project_root() / path


def ensure_directory(path_like: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    path = resolve_path(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent_dir(path_like: str | Path) -> Path:
    """Create a file's parent directory if needed."""
    path = resolve_path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def to_serializable(value: Any) -> Any:
    """Convert common non-JSON-native values into serializable types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    return value


def write_json(path_like: str | Path, payload: Any) -> Path:
    """Write JSON with consistent formatting."""
    path = ensure_parent_dir(path_like)
    path.write_text(
        json.dumps(to_serializable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def read_json(path_like: str | Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary."""
    path = resolve_path(path_like)
    return json.loads(path.read_text(encoding="utf-8"))
