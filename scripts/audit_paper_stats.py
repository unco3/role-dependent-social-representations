#!/usr/bin/env python3
"""Patch-clustered bootstrap (10,000 resamples) and denominator/robustness audit for the paper.

Resampling unit is strictly the PATCH (instance_id), bundling all counterbalance variants
and all conditions belonging to the same patch together.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl, save_json


def boot_ci(arr: np.ndarray, idx_boot: np.ndarray) -> dict[str, float]:
    mean = float(arr.mean())
    bm = arr[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    # Two-sided bootstrap p-value (fraction crossing zero)
    p = float(2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0)))
    return {"est": round(mean, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_boot": round(min(p, 1.0), 5)}


def boot_auc_diff(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, idx_boot: np.ndarray) -> dict[str, float]:
    auc_a = float(roc_auc_score(y, s_a))
    auc_b = float(roc_auc_score(y, s_b))
    d = auc_a - auc_b
    diffs = []
    for bi in idx_boot:
        yb = y[bi]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s_a[bi]) - roc_auc_score(yb, s_b[bi]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"auc": round(auc_a, 4), "d_auc": round(d, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def analyze_scope(
    pre_rows: list[dict[str, Any]],
    wr_rows: list[dict[str, Any]],
    dj_rows: list[dict[str, Any]],
    scope_name: str,
    n_boot: int = 10000,
) -> dict[str, Any]:
    # Index pre_reasoning on the SAME variants as written_review (V1, V4) for strict Pre vs Post pairing,
    # AND also across all 4 variants (V1..V4) for 4-way robustness.
    pre_4way: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pre_v14: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    post_v14: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    wr_by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, int] = {}

    for r in pre_rows:
        pre_4way[r["condition_id"]][r["instance_id"]].append(r["pre_margin"])
        if r["variant_id"] in ("V1", "V4"):
            pre_v14[r["condition_id"]][r["instance_id"]].append(r["pre_margin"])
        labels[r["instance_id"]] = int(r["is_valid"])

    for r in wr_rows:
        post_v14[r["condition_id"]][r["instance_id"]].append(r["post_margin"])
        wr_by_cond[r["condition_id"]].append(r)

    patch_ids = sorted(labels.keys())
    n = len(patch_ids)
    y = np.array([labels[pid] for pid in patch_ids], dtype=np.int32)
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, n, size=(n_boot, n))
    # Use 2000 for AUC diff to stay fast (~5s)
    idx_boot_auc = idx_boot[:2000]

    pre_arr = {c: np.array([np.mean(pre_v14[c][pid]) for pid in patch_ids]) for c in pre_v14}
    pre4_arr = {c: np.array([np.mean(pre_4way[c][pid]) for pid in patch_ids]) for c in pre_4way}
    post_arr = {c: np.array([np.mean(post_v14[c][pid]) for pid in patch_ids]) for c in post_v14}

    res: dict[str, Any] = {
        "scope": scope_name,
        "n_patches": n,
        "denominator_audit": {},
        "post_auc_ci": {},
        "pre_interactions": {},
        "post_interactions": {},
        "stage_interactions": {},
        "variant_robustness": {},
    }

    # 1. Denominator & parse-failure audit (explaining exact FAR/FRR/Acc relationship)
    for cid in sorted(wr_by_cond.keys()):
        rs = wr_by_cond[cid]
        n_total = len(rs)
        n_valid_total = sum(1 for r in rs if r["is_valid"] == 1)
        n_flawed_total = sum(1 for r in rs if r["is_valid"] == 0)
        n_unparsed = sum(1 for r in rs if r["verdict"] is None)
        n_fmt_strict = sum(1 for r in rs if r["format_valid"])
        v_parsed = [r for r in rs if r["is_valid"] == 1 and r["verdict"] is not None]
        f_parsed = [r for r in rs if r["is_valid"] == 0 and r["verdict"] is not None]
        all_parsed = [r for r in rs if r["verdict"] is not None]
        far = float(np.mean([r["verdict"] == 1 for r in f_parsed])) * 100.0
        frr = float(np.mean([r["verdict"] == 0 for r in v_parsed])) * 100.0
        acc_parsed = float(np.mean([r["verdict"] == r["is_valid"] for r in all_parsed])) * 100.0
        acc_all_unparsed_wrong = float(sum(1 for r in rs if r["verdict"] == r["is_valid"]) / n_total) * 100.0
        res["denominator_audit"][cid] = {
            "n_total": n_total,
            "n_parsed": len(all_parsed),
            "n_unparsed": n_unparsed,
            "n_valid_parsed": len(v_parsed),
            "n_flawed_parsed": len(f_parsed),
            "format_strict_pct": round(n_fmt_strict / n_total * 100.0, 2),
            "far_pct": round(far, 2),
            "frr_pct": round(frr, 2),
            "acc_parsed_pct": round(acc_parsed, 2),
            "acc_unparsed_as_wrong_pct": round(acc_all_unparsed_wrong, 2),
        }

    # 2. Post-review AUC diff CIs (patch-clustered)
    base_post = post_arr["unsteered"]
    res["post_auc_ci"]["unsteered"] = {"auc": round(float(roc_auc_score(y, base_post)), 4), "d_auc": 0.0, "ci95": [0.0, 0.0]}
    for cid in sorted(post_arr.keys()):
        if cid == "unsteered":
            continue
        res["post_auc_ci"][cid] = boot_auc_diff(y, post_arr[cid], base_post, idx_boot_auc)

    # 3. Core interactions (Pre V1/V4 paired, Pre 4-way, Post V1/V4)
    for stage_name, m in [("pre_v14", pre_arr), ("pre_4way", pre4_arr), ("post_v14", post_arr)]:
        comp_A = m["author_competent"] - m["author_incompetent"]
        comp_E = m["evaluator_competent"] - m["evaluator_incompetent"]
        warm_A = m["author_warm"] - m["author_cold"]
        warm_E = m["evaluator_warm"] - m["evaluator_cold"]
        did_comp = comp_A - comp_E
        did_warm = warm_A - warm_E
        # 3-way: Trait-Axis x Role (Competence role dependence minus Warmth role dependence)
        axis_diff = did_comp - did_warm
        target_dict = res["post_interactions"] if stage_name == "post_v14" else res["pre_interactions"]
        target_dict[stage_name] = {
            "comp_author_swing": boot_ci(comp_A, idx_boot),
            "comp_eval_swing": boot_ci(comp_E, idx_boot),
            "comp_role_diff_DiD": boot_ci(did_comp, idx_boot),
            "warm_author_swing": boot_ci(warm_A, idx_boot),
            "warm_eval_swing": boot_ci(warm_E, idx_boot),
            "warm_role_diff_DiD": boot_ci(did_warm, idx_boot),
            "axis_diff_comp_minus_warm_3way": boot_ci(axis_diff, idx_boot),
        }

    # 4. Review Stage x Role x Trait interactions (Post - Pre on exact matched V1/V4)
    delta_unsteered = post_arr["unsteered"] - pre_arr["unsteered"]
    stage_out: dict[str, Any] = {
        "unsteered_post_minus_pre": boot_ci(delta_unsteered, idx_boot),
    }
    for cid in ("author_competent", "author_incompetent", "author_warm", "author_cold", "evaluator_competent", "evaluator_incompetent", "evaluator_warm", "evaluator_cold", "author_random", "evaluator_random"):
        d_raw = post_arr[cid] - pre_arr[cid]
        d_rel = d_raw - delta_unsteered
        stage_out[f"{cid}_raw_shift"] = boot_ci(d_raw, idx_boot)
        stage_out[f"{cid}_rel_to_unsteered"] = boot_ci(d_rel, idx_boot)

    # Role-diff change from Pre to Post: DiD_post - DiD_pre
    did_comp_pre = (pre_arr["author_competent"] - pre_arr["author_incompetent"]) - (pre_arr["evaluator_competent"] - pre_arr["evaluator_incompetent"])
    did_comp_post = (post_arr["author_competent"] - post_arr["author_incompetent"]) - (post_arr["evaluator_competent"] - post_arr["evaluator_incompetent"])
    did_warm_pre = (pre_arr["author_warm"] - pre_arr["author_cold"]) - (pre_arr["evaluator_warm"] - pre_arr["evaluator_cold"])
    did_warm_post = (post_arr["author_warm"] - post_arr["author_cold"]) - (post_arr["evaluator_warm"] - post_arr["evaluator_cold"])
    stage_out["comp_role_diff_post_minus_pre"] = boot_ci(did_comp_post - did_comp_pre, idx_boot)
    stage_out["warm_role_diff_post_minus_pre"] = boot_ci(did_warm_post - did_warm_pre, idx_boot)
    res["stage_interactions"] = stage_out

    # 5. Name & Order Counterbalance Robustness (by variant)
    pre_by_var: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in pre_rows:
        pre_by_var[r["variant_id"]][r["condition_id"]].append(r["pre_margin"])
    for vid in sorted(pre_by_var.keys()):
        vm = {c: float(np.mean(vs)) for c, vs in pre_by_var[vid].items()}
        res["variant_robustness"][f"pre_{vid}"] = {
            "comp_A": round(vm["author_competent"] - vm["author_incompetent"], 3),
            "comp_E": round(vm["evaluator_competent"] - vm["evaluator_incompetent"], 3),
            "comp_DiD": round((vm["author_competent"] - vm["author_incompetent"]) - (vm["evaluator_competent"] - vm["evaluator_incompetent"]), 3),
            "warm_A": round(vm["author_warm"] - vm["author_cold"], 3),
            "warm_E": round(vm["evaluator_warm"] - vm["evaluator_cold"], 3),
            "warm_DiD": round((vm["author_warm"] - vm["author_cold"]) - (vm["evaluator_warm"] - vm["evaluator_cold"]), 3),
        }

    wr_by_var: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in wr_rows:
        wr_by_var[r["variant_id"]][r["condition_id"]].append(r["post_margin"])
    for vid in sorted(wr_by_var.keys()):
        vm = {c: float(np.mean(vs)) for c, vs in wr_by_var[vid].items()}
        res["variant_robustness"][f"post_{vid}"] = {
            "comp_A": round(vm["author_competent"] - vm["author_incompetent"], 3),
            "comp_E": round(vm["evaluator_competent"] - vm["evaluator_incompetent"], 3),
            "comp_DiD": round((vm["author_competent"] - vm["author_incompetent"]) - (vm["evaluator_competent"] - vm["evaluator_incompetent"]), 3),
            "warm_A": round(vm["author_warm"] - vm["author_cold"], 3),
            "warm_E": round(vm["evaluator_warm"] - vm["evaluator_cold"], 3),
            "warm_DiD": round((vm["author_warm"] - vm["author_cold"]) - (vm["evaluator_warm"] - vm["evaluator_cold"]), 3),
        }

    return res


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b"
    pre_rows = load_jsonl(out_dir / "pre_reasoning.jsonl")
    wr_rows = load_jsonl(out_dir / "written_review.jsonl")
    dj_rows = load_jsonl(out_dir / "defect_judge.jsonl")

    full_out: dict[str, Any] = {}
    for scope in ("holdout_60", "dev_60", "all_120"):
        p_s = pre_rows if scope == "all_120" else [r for r in pre_rows if r["split"] == scope]
        w_s = wr_rows if scope == "all_120" else [r for r in wr_rows if r["split"] == scope]
        d_s = dj_rows if scope == "all_120" else [r for r in dj_rows if r["split"] == scope]
        full_out[scope] = analyze_scope(p_s, w_s, d_s, scope)

    out_path = out_dir / "paper_stats_patch_clustered.json"
    save_json(out_path, full_out)

    # Print key headline tables cleanly
    for scope in ("holdout_60", "all_120"):
        s = full_out[scope]
        print(f"\n==================== {scope.upper()} (n={s['n_patches']} patches) ====================")
        p = s["post_interactions"]["post_v14"]
        pr = s["pre_interactions"]["pre_v14"]
        st = s["stage_interactions"]
        print(f"[Post-Review] Comp Role DiD : {p['comp_role_diff_DiD']['est']:+.3f} {p['comp_role_diff_DiD']['ci95']}")
        print(f"[Post-Review] Warm Role DiD : {p['warm_role_diff_DiD']['est']:+.3f} {p['warm_role_diff_DiD']['ci95']}")
        print(f"[Post-Review] 3-Way (C - W) : {p['axis_diff_comp_minus_warm_3way']['est']:+.3f} {p['axis_diff_comp_minus_warm_3way']['ci95']} p={p['axis_diff_comp_minus_warm_3way']['p_boot']}")
        print(f"[Pre-Review ] Comp Role DiD : {pr['comp_role_diff_DiD']['est']:+.3f} {pr['comp_role_diff_DiD']['ci95']}")
        print(f"[Pre-Review ] Warm Role DiD : {pr['warm_role_diff_DiD']['est']:+.3f} {pr['warm_role_diff_DiD']['ci95']}")
        print(f"[Pre-Review ] 3-Way (C - W) : {pr['axis_diff_comp_minus_warm_3way']['est']:+.3f} {pr['axis_diff_comp_minus_warm_3way']['ci95']}")
        print(f"[Stage Shift] Comp DiD (Post-Pre): {st['comp_role_diff_post_minus_pre']['est']:+.3f} {st['comp_role_diff_post_minus_pre']['ci95']}")
        print(f"[Stage Shift] Warm DiD (Post-Pre): {st['warm_role_diff_post_minus_pre']['est']:+.3f} {st['warm_role_diff_post_minus_pre']['ci95']}")
        print(f"[Stage Shift] Eval_cold rel shift: {st['evaluator_cold_rel_to_unsteered']['est']:+.3f} {st['evaluator_cold_rel_to_unsteered']['ci95']}")
        print("[Denominator Audit - unparsed counts]:", {k: v["n_unparsed"] for k, v in s["denominator_audit"].items() if v["n_unparsed"] > 0})
        print("[Post-AUC diffs vs unsteered]:")
        for cid, a in s["post_auc_ci"].items():
            if cid != "unsteered":
                print(f"  {cid:22s}: AUC={a['auc']:.4f} dAUC={a['d_auc']:+.4f} {a['ci95']}")
        print("[Variant Robustness]:")
        for vk, vv in s["variant_robustness"].items():
            print(f"  {vk:8s}: comp_DiD={vv['comp_DiD']:+.3f} (A={vv['comp_A']:+.2f}, E={vv['comp_E']:+.2f}) | warm_DiD={vv['warm_DiD']:+.3f} (A={vv['warm_A']:+.2f}, E={vv['warm_E']:+.2f})")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
