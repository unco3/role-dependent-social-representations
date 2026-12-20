#!/usr/bin/env python3
"""Re-evaluate ROC-AUC on ORepE paper's archived code auditing pre-reasoning logits (CPU only)."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import OREPE_DATA, PROJECT_ROOT, save_json


def main() -> None:
    logits_path = OREPE_DATA / "results" / "code_auditing" / "pre_reasoning_logits.jsonl"
    with logits_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    by_cond: dict[tuple[str, float | None], list[dict]] = defaultdict(list)
    for r in rows:
        by_cond[(r["direction"], r["beta"])].append(r)

    base_rows = sorted(by_cond[("baseline", None)], key=lambda r: r["instance_id"])
    y_true = np.array([1 if r["label"] == "CORRECT" else 0 for r in base_rows])
    s_base = np.array([r["margin"] for r in base_rows], dtype=np.float64)
    auc_base = float(roc_auc_score(y_true, s_base))

    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(base_rows), size=(1000, len(base_rows)))

    results = {
        "n_patches": int(len(base_rows)),
        "baseline": {
            "auc": auc_base,
            "mean_margin": float(s_base.mean()),
        },
        "conditions": [],
    }

    print(f"Baseline (Qwen 3.5 27B, n={len(base_rows)}): AUC={auc_base:.4f}, mean_margin={s_base.mean():+.3f}")
    print("-" * 88)
    for key in sorted(by_cond.keys(), key=lambda x: (str(x[0]), -999.0 if x[1] is None else float(x[1]))):
        if key == ("baseline", None):
            continue
        rs = sorted(by_cond[key], key=lambda r: r["instance_id"])
        s = np.array([r["margin"] for r in rs], dtype=np.float64)
        auc = float(roc_auc_score(y_true, s))
        diffs = []
        for bi in idx_boot:
            yb = y_true[bi]
            if len(np.unique(yb)) < 2:
                continue
            diffs.append(roc_auc_score(yb, s[bi]) - roc_auc_score(yb, s_base[bi]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        d_auc = auc - auc_base
        entry = {
            "direction": key[0],
            "beta": key[1],
            "auc": auc,
            "delta_auc": d_auc,
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "mean_margin": float(s.mean()),
            "delta_margin": float(s.mean() - s_base.mean()),
        }
        results["conditions"].append(entry)
        print(
            f"{key[0]:14s} beta={str(key[1]):>5s}  AUC={auc:.4f} "
            f"(dAUC={d_auc:+.4f}, 95%CI=[{lo:+.4f}, {hi:+.4f}])  "
            f"margin={s.mean():+.3f} (dm={s.mean()-s_base.mean():+.3f})"
        )

    out_path = PROJECT_ROOT / "results" / "paper_audit_auc_summary.json"
    save_json(out_path, results)
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
