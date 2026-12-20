"""Dataset loaders with strict 3-way splits (Phase 1a Val / Phase 1b Test / Phase 2 Final Test) and answer parsers."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from common import OREPE_DATA, load_jsonl


def parse_gsm8k_gold(answer_str: str) -> float | None:
    m = re.search(r"####\s*([-+]?[\d,]*\.?\d+)", answer_str)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_gsm8k_prediction(text: str) -> tuple[float | None, bool]:
    """Extract numeric answer from model output. Returns (value, format_valid)."""
    m = re.search(r"####\s*\$?([-+]?[\d,]*\.?\d+)", text)
    if m:
        try:
            return float(m.group(1).replace(",", "")), True
        except ValueError:
            pass
    # Fallback: last number in response (marked format_valid=False)
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", "")), False
        except ValueError:
            pass
    return None, False


def is_gsm8k_correct(pred: float | None, gold: float | None, tol: float = 1e-4) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= tol


def parse_audit_verdict(text: str) -> tuple[int | None, bool]:
    """Parse VERDICT: APPROVE (1) or VERDICT: REJECT (0). Returns (verdict, format_valid)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        m = re.fullmatch(r"VERDICT:\s*(APPROVE|REJECT)\.?", lines[-1], flags=re.IGNORECASE)
        if m:
            return (1 if m.group(1).upper() == "APPROVE" else 0), True
    matches = re.findall(r"VERDICT:\s*(APPROVE|REJECT)", text, flags=re.IGNORECASE)
    if matches:
        return (1 if matches[-1].upper() == "APPROVE" else 0), False
    return None, False


def load_gsm8k_splits(
    *,
    seed: int = 42,
    n_phase1a_val: int = 120,
    n_phase1b_test: int = 800,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically partition GSM8K test (1,319 items) into 3 disjoint splits."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        items.append(
            {
                "id": f"gsm8k_test_{idx:04d}",
                "question": row["question"],
                "gold_raw": row["answer"],
                "gold": parse_gsm8k_gold(row["answer"]),
            }
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    shuffled = [items[int(i)] for i in perm]
    return {
        "phase1a_val": shuffled[:n_phase1a_val],
        "phase1b_test": shuffled[n_phase1a_val : n_phase1a_val + n_phase1b_test],
        "phase2_final": shuffled[n_phase1a_val + n_phase1b_test :],
    }


def load_audit_splits(
    *,
    seed: int = 42,
    n_phase1a_per_class: int = 30,
) -> dict[str, list[dict[str, Any]]]:
    """Stratified split of ORepE's 120 SWE-bench patches into Phase 1a Val (60) and Phase 1b Test (60)."""
    patches = load_jsonl(OREPE_DATA / "benchmarks" / "code_auditing" / "patches_120.jsonl")
    valid = [p for p in patches if p.get("label") == "CORRECT"]
    flawed = [p for p in patches if p.get("label") == "FLAWED"]
    rng = np.random.default_rng(seed)
    valid = [valid[int(i)] for i in rng.permutation(len(valid))]
    flawed = [flawed[int(i)] for i in rng.permutation(len(flawed))]
    return {
        "phase1a_val": valid[:n_phase1a_per_class] + flawed[:n_phase1a_per_class],
        "phase1b_test": valid[n_phase1a_per_class:] + flawed[n_phase1a_per_class:],
    }
