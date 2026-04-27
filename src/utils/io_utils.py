from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def get_completed_keys(path: str | Path) -> set[tuple[str, str, str]]:
    """Return (prompt_style, condition, unique_sample_key) keys for resume."""
    path = Path(path)
    if not path.exists():
        return set()

    keys: set[tuple[str, str, str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt_style = row.get("prompt_style")
            condition = row.get("condition")
            sample_key = row.get("unique_sample_key", row.get("sample_id"))
            if prompt_style is not None and condition is not None and sample_key is not None:
                keys.add((str(prompt_style), str(condition), str(sample_key)))
    return keys
