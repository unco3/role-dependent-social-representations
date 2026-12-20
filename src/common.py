"""Common utilities for Right Audience experiments (resumable JSONL, seeding, ORepE import)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OREPE_SRC = PROJECT_ROOT / "external" / "Social-Representations-ORepE" / "src"
OREPE_DATA = PROJECT_ROOT / "external" / "Social-Representations-ORepE" / "data"

if OREPE_SRC.is_dir() and str(OREPE_SRC) not in sys.path:
    sys.path.insert(0, str(OREPE_SRC))


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_completed_keys(path: Path, key_fields: Iterable[str]) -> set[tuple[Any, ...]]:
    fields = list(key_fields)
    done: set[tuple[Any, ...]] = set()
    for row in load_jsonl(path):
        done.add(tuple(row.get(k) for k in fields))
    return done


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
