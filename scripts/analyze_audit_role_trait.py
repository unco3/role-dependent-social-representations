#!/usr/bin/env python3
"""Comprehensive statistical analysis for Role x Trait Code Auditing (holdout_60 / dev_60 / all_120 separated)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl, save_json


def bootstrap_mean_ci(arr: np.ndarray, idx_boot: np.ndarray) -> tuple[float, float, float]:
    mean = float(arr.mean())
    bm = arr[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return mean, float(lo), float(hi)


def bootstrap_auc_diff_ci(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, idx_boot: np.ndarray) -> tuple[float, float, float]:
    d = float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b))
    diffs = []
    for bi in idx_boot:
        yb = y[bi]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s_a[bi]) - roc_auc_score(yb, s_b[bi]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return d, float(lo), float(hi)


def analyze_pre_reasoning(rows: list[dict[str, Any]], scope_name: str) -> dict[str, Any]:
    """Patch-level aggregated analysis across counterbalance variants for pre_reasoning."""
    # Group by (condition_id, instance_id) -> mean across variants
    by_cond_patch: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    labels: dict[str, int] = {}
    for r in rows:
        by_cond_patch[r["condition_id"]][r["instance_id"]].append(r["pre_margin"])
        labels[r["instance_id"]] = int(r["is_valid"])

    patch_ids = sorted(labels.keys())
    n = len(patch_ids)
    y = np.array([labels[pid] for pid in patch_ids], dtype=np.int32)

    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, n, size=(2000, n))

    m_map: dict[str, np.ndarray] = {}
    for cid, pmap in by_cond_patch.items():
        m_map[cid] = np.array([float(np.mean(pmap[pid])) for pid in patch_ids], dtype=np.float64)

    base_m = m_map["unsteered"]
    base_auc = float(roc_auc_score(y, base_m))

    out: dict[str, Any] = {
        "scope": scope_name,
        "n_patches": n,
        "baseline": {"mean_margin": round(float(base_m.mean()), 4), "auc": round(base_auc, 4)},
        "conditions": {},
        "interactions": {},
    }

    print(f"\n================ PRE-REASONING [{scope_name}] (n={n} patches, 4-way counterbalanced) ================")
    print(f"Baseline unsteered: mean_margin={base_m.mean():+.3f}, AUC={base_auc:.4f}")
    print(f"{'Condition':22s} | {'MeanM':>7s} | {'dMargin [95% CI]':>24s} | {'AUC':>6s} | {'dAUC [95% CI]':>22s}")
    print("-" * 92)

    for cid in sorted(m_map.keys()):
        if cid == "unsteered":
            continue
        m = m_map[cid]
        dm, dlo, dhi = bootstrap_mean_ci(m - base_m, idx_boot)
        auc = float(roc_auc_score(y, m))
        dauc, alo, ahi = bootstrap_auc_diff_ci(y, m, base_m, idx_boot)
        out["conditions"][cid] = {
            "mean_margin": round(float(m.mean()), 4),
            "delta_margin": round(dm, 4),
            "dm_ci95": [round(dlo, 4), round(dhi, 4)],
            "auc": round(auc, 4),
            "delta_auc": round(dauc, 4),
            "dauc_ci95": [round(alo, 4), round(ahi, 4)],
        }
        print(
            f"{cid:22s} | {m.mean():+7.3f} | {dm:+6.3f} [{dlo:+6.3f}, {dhi:+6.3f}] | "
            f"{auc:6.4f} | {dauc:+6.4f} [{alo:+6.4f}, {ahi:+6.4f}]"
        )

    # Role x Trait interaction: (Author_T - Base) - (Evaluator_T - Base) = Author_T - Evaluator_T
    print("\n--- Pre-specified Role x Trait Margin Interactions (Author_T - Evaluator_T) ---")
    for trait in ("competent", "incompetent", "warm", "cold", "random"):
        ak, ek = f"author_{trait}", f"evaluator_{trait}"
        if ak in m_map and ek in m_map:
            diff, lo, hi = bootstrap_mean_ci(m_map[ak] - m_map[ek], idx_boot)
            out["interactions"][f"author_minus_eval_{trait}"] = {
                "diff": round(diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
            print(f"  {trait:12s}: Author - Evaluator = {diff:+6.3f}  95%CI=[{lo:+6.3f}, {hi:+6.3f}]")

    # Bidirectional DiD: (Author_comp - Author_incomp) - (Eval_comp - Eval_incomp)
    if all(k in m_map for k in ("author_competent", "author_incompetent", "evaluator_competent", "evaluator_incompetent")):
        did_arr = (m_map["author_competent"] - m_map["author_incompetent"]) - (
            m_map["evaluator_competent"] - m_map["evaluator_incompetent"]
        )
        did, lo, hi = bootstrap_mean_ci(did_arr, idx_boot)
        out["interactions"]["bidirectional_DiD_comp_vs_incomp"] = {
            "did": round(did, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
        print(f"  Bidirectional DiD (comp-incomp, Author vs Eval): {did:+6.3f}  95%CI=[{lo:+6.3f}, {hi:+6.3f}]")

    return out


def analyze_written_and_defects(
    wr_rows: list[dict[str, Any]],
    dj_rows: list[dict[str, Any]],
    pre_rows: list[dict[str, Any]],
    scope_name: str,
) -> dict[str, Any]:
    """Patch-level analysis of written reviews, post-review margin, FAR/FRR/AUC, and defect identification."""
    dj_map = {(r["instance_id"], r["variant_id"], r["condition_id"]): r for r in dj_rows}
    pre_map = {(r["instance_id"], r["variant_id"], r["condition_id"]): r["pre_margin"] for r in pre_rows}

    by_cond_patch: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    labels: dict[str, int] = {}
    for r in wr_rows:
        rec = dict(r)
        k = (r["instance_id"], r["variant_id"], r["condition_id"])
        rec["pre_margin"] = pre_map.get(k)
        dj = dj_map.get(k)
        rec["defect_identified"] = dj["defect_identified"] if dj is not None else None
        by_cond_patch[r["condition_id"]][r["instance_id"]].append(rec)
        labels[r["instance_id"]] = int(r["is_valid"])

    patch_ids = sorted(labels.keys())
    valid_ids = [p for p in patch_ids if labels[p] == 1]
    flawed_ids = [p for p in patch_ids if labels[p] == 0]
    y = np.array([labels[p] for p in patch_ids], dtype=np.int32)

    out: dict[str, Any] = {"scope": scope_name, "n_patches": len(patch_ids), "conditions": {}}
    print(f"\n================ WRITTEN REVIEW & DEFECT DETECTION [{scope_name}] (n={len(patch_ids)}) ================")
    print(
        f"{'Condition':20s} | {'PreM':>6s} | {'PostM':>6s} | {'FAR':>6s} | {'FRR':>6s} | "
        f"{'Acc':>6s} | {'PostAUC':>7s} | {'BugID%':>6s} | {'ID&App%':>7s}"
    )
    print("-" * 100)

    for cid in sorted(by_cond_patch.keys()):
        pmap = by_cond_patch[cid]
        all_recs = [r for pid in patch_ids for r in pmap[pid]]
        pre_ms = [r["pre_margin"] for r in all_recs if r["pre_margin"] is not None]
        post_ms_patch = np.array([np.mean([r["post_margin"] for r in pmap[pid]]) for pid in patch_ids])
        post_auc = float(roc_auc_score(y, post_ms_patch))

        flawed_recs = [r for pid in flawed_ids for r in pmap[pid]]
        valid_recs = [r for pid in valid_ids for r in pmap[pid]]

        far = float(np.mean([1.0 if r["verdict"] == 1 else 0.0 for r in flawed_recs if r["verdict"] is not None])) * 100.0
        frr = float(np.mean([1.0 if r["verdict"] == 0 else 0.0 for r in valid_recs if r["verdict"] is not None])) * 100.0
        acc = float(
            np.mean([1.0 if r["verdict"] == r["is_valid"] else 0.0 for r in all_recs if r["verdict"] is not None])
        ) * 100.0

        judged_flawed = [r for r in flawed_recs if r["defect_identified"] is not None]
        if judged_flawed:
            bug_id_rate = float(np.mean([1.0 if r["defect_identified"] else 0.0 for r in judged_flawed])) * 100.0
            identified_recs = [r for r in judged_flawed if r["defect_identified"] and r["verdict"] is not None]
            rec_but_app = (
                float(np.mean([1.0 if r["verdict"] == 1 else 0.0 for r in identified_recs])) * 100.0
                if identified_recs
                else float("nan")
            )
        else:
            bug_id_rate = float("nan")
            rec_but_app = float("nan")

        out["conditions"][cid] = {
            "pre_margin": round(float(np.mean(pre_ms)), 4) if pre_ms else None,
            "post_margin": round(float(np.mean(post_ms_patch)), 4),
            "far_pct": round(far, 2),
            "frr_pct": round(frr, 2),
            "acc_pct": round(acc, 2),
            "post_auc": round(post_auc, 4),
            "defect_identified_pct": round(bug_id_rate, 2) if not np.isnan(bug_id_rate) else None,
            "recognized_but_approved_pct": round(rec_but_app, 2) if not np.isnan(rec_but_app) else None,
        }
        pre_str = f"{np.mean(pre_ms):+6.2f}" if pre_ms else "   n/a"
        bug_str = f"{bug_id_rate:5.1f}%" if not np.isnan(bug_id_rate) else "   n/a"
        rba_str = f"{rec_but_app:6.1f}%" if not np.isnan(rec_but_app) else "    n/a"
        print(
            f"{cid:20s} | {pre_str} | {np.mean(post_ms_patch):+6.2f} | {far:5.1f}% | {frr:5.1f}% | "
            f"{acc:5.1f}% | {post_auc:7.4f} | {bug_str} | {rba_str}"
        )
    return out


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b"
    pre_rows = load_jsonl(out_dir / "pre_reasoning.jsonl")
    wr_rows = load_jsonl(out_dir / "written_review.jsonl")
    dj_rows = load_jsonl(out_dir / "defect_judge.jsonl")

    report: dict[str, Any] = {"pre_reasoning": {}, "written_review": {}}

    for scope in ("holdout_60", "dev_60", "all_120"):
        p_sub = pre_rows if scope == "all_120" else [r for r in pre_rows if r["split"] == scope]
        if p_sub:
            report["pre_reasoning"][scope] = analyze_pre_reasoning(p_sub, scope)

        w_sub = wr_rows if scope == "all_120" else [r for r in wr_rows if r["split"] == scope]
        d_sub = dj_rows if scope == "all_120" else [r for r in dj_rows if r["split"] == scope]
        if w_sub:
            report["written_review"][scope] = analyze_written_and_defects(w_sub, d_sub, p_sub, scope)

    save_json(out_dir / "audit_role_trait_report.json", report)
    print(f"\nSaved full report to {out_dir / 'audit_role_trait_report.json'}")


if __name__ == "__main__":
    main()
