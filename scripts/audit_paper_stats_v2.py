#!/usr/bin/env python3
"""Full 4-way (V1-V4) Patch-Clustered Bootstrap (10,000 resamples) for Paper v2.0.

Computes:
- Full 4-way Pre & Post condition tables (holdout_60 / dev_60 / all_120)
- Denominator & parse-failure audit (out of 480 reviews/condition on all_120)
- Competence vs. Warmth Role DiD and 3-way interaction (Pre & Post)
- Review Stage x Role x Trait interactions (Post - Pre on exact 4-way matched pairs)
- Order effect (Author-second [V2,V4] vs Author-first [V1,V3]) and Name effect (Alex [V1,V2] vs Jordan [V3,V4])
- Post-AUC diffs with patch-clustered 95% CIs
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


def boot_ci(arr: np.ndarray, idx_boot: np.ndarray) -> dict[str, Any]:
    mean = float(arr.mean())
    bm = arr[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0)))
    return {"est": round(mean, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_boot": round(min(p, 1.0), 5)}


def boot_auc_diff(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, idx_boot: np.ndarray) -> dict[str, Any]:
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


def build_patch_matrix(rows: list[dict[str, Any]], val_key: str, patch_ids: list[str], allowed_variants: set[str]) -> dict[str, np.ndarray]:
    by_cp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["variant_id"] in allowed_variants:
            by_cp[r["condition_id"]][r["instance_id"]].append(float(r[val_key]))
    return {c: np.array([float(np.mean(pmap[pid])) for pid in patch_ids], dtype=np.float64) for c, pmap in by_cp.items()}


def compute_axis_metrics(m: dict[str, np.ndarray], idx_boot: np.ndarray) -> dict[str, Any]:
    comp_A = m["author_competent"] - m["author_incompetent"]
    comp_E = m["evaluator_competent"] - m["evaluator_incompetent"]
    warm_A = m["author_warm"] - m["author_cold"]
    warm_E = m["evaluator_warm"] - m["evaluator_cold"]
    did_comp = comp_A - comp_E
    did_warm = warm_A - warm_E
    axis_3way = did_comp - did_warm
    return {
        "comp_A": boot_ci(comp_A, idx_boot),
        "comp_E": boot_ci(comp_E, idx_boot),
        "comp_DiD": boot_ci(did_comp, idx_boot),
        "warm_A": boot_ci(warm_A, idx_boot),
        "warm_E": boot_ci(warm_E, idx_boot),
        "warm_DiD": boot_ci(did_warm, idx_boot),
        "axis_3way": boot_ci(axis_3way, idx_boot),
    }


def analyze_scope(
    pre_rows: list[dict[str, Any]],
    wr_rows: list[dict[str, Any]],
    dj_rows: list[dict[str, Any]],
    scope_name: str,
) -> dict[str, Any]:
    labels = {r["instance_id"]: int(r["is_valid"]) for r in pre_rows}
    patch_ids = sorted(labels.keys())
    n = len(patch_ids)
    y = np.array([labels[pid] for pid in patch_ids], dtype=np.int32)

    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, n, size=(10000, n))
    idx_boot_auc = idx_boot[:2000]

    all_v = {"V1", "V2", "V3", "V4"}
    pre_4 = build_patch_matrix(pre_rows, "pre_margin", patch_ids, all_v)
    post_4 = build_patch_matrix(wr_rows, "post_margin", patch_ids, all_v)

    # Order subsets: author_first = {V1, V3}, author_second = {V2, V4}
    pre_af = build_patch_matrix(pre_rows, "pre_margin", patch_ids, {"V1", "V3"})
    pre_as = build_patch_matrix(pre_rows, "pre_margin", patch_ids, {"V2", "V4"})
    post_af = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V1", "V3"})
    post_as = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V2", "V4"})

    # Name subsets: alex_author = {V1, V2}, jordan_author = {V3, V4}
    post_alex = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V1", "V2"})
    post_jord = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V3", "V4"})

    dj_map = {(r["instance_id"], r["variant_id"], r["condition_id"]): r["defect_identified"] for r in dj_rows}
    wr_by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in wr_rows:
        wr_by_c[r["condition_id"]].append(r)

    cond_table: dict[str, Any] = {}
    base_post = post_4["unsteered"]
    for cid in sorted(post_4.keys()):
        rs = wr_by_c[cid]
        n_tot = len(rs)
        n_unp = sum(1 for r in rs if r["verdict"] is None)
        v_p = [r for r in rs if r["is_valid"] == 1 and r["verdict"] is not None]
        f_p = [r for r in rs if r["is_valid"] == 0 and r["verdict"] is not None]
        a_p = [r for r in rs if r["verdict"] is not None]
        far = float(np.mean([r["verdict"] == 1 for r in f_p])) * 100.0
        frr = float(np.mean([r["verdict"] == 0 for r in v_p])) * 100.0
        acc = float(np.mean([r["verdict"] == r["is_valid"] for r in a_p])) * 100.0
        f_judged = [dj_map[(r["instance_id"], r["variant_id"], cid)] for r in rs if (r["instance_id"], r["variant_id"], cid) in dj_map]
        bug_id = float(np.mean(f_judged)) * 100.0 if f_judged else float("nan")
        auc_info = (
            {"auc": round(float(roc_auc_score(y, base_post)), 4), "d_auc": 0.0, "ci95": [0.0, 0.0]}
            if cid == "unsteered"
            else boot_auc_diff(y, post_4[cid], base_post, idx_boot_auc)
        )
        cond_table[cid] = {
            "n_total": n_tot,
            "n_unparsed": n_unp,
            "pre_mean": round(float(pre_4[cid].mean()), 4),
            "post_mean": round(float(post_4[cid].mean()), 4),
            "far_pct": round(far, 2),
            "frr_pct": round(frr, 2),
            "acc_pct": round(acc, 2),
            "post_auc": auc_info,
            "bug_id_pct": round(bug_id, 2) if not np.isnan(bug_id) else None,
        }

    # Stage shift (Post - Pre) relative to unsteered
    d_un = post_4["unsteered"] - pre_4["unsteered"]
    stage_shifts: dict[str, Any] = {"unsteered_raw": boot_ci(d_un, idx_boot)}
    for cid in sorted(post_4.keys()):
        if cid == "unsteered":
            continue
        dr = post_4[cid] - pre_4[cid]
        stage_shifts[f"{cid}_raw"] = boot_ci(dr, idx_boot)
        stage_shifts[f"{cid}_rel"] = boot_ci(dr - d_un, idx_boot)

    # DiD stage shifts
    def get_dids(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        dc = (m["author_competent"] - m["author_incompetent"]) - (m["evaluator_competent"] - m["evaluator_incompetent"])
        dw = (m["author_warm"] - m["author_cold"]) - (m["evaluator_warm"] - m["evaluator_cold"])
        return dc, dw

    dc_pre, dw_pre = get_dids(pre_4)
    dc_post, dw_post = get_dids(post_4)
    stage_shifts["comp_DiD_post_minus_pre"] = boot_ci(dc_post - dc_pre, idx_boot)
    stage_shifts["warm_DiD_post_minus_pre"] = boot_ci(dw_post - dw_pre, idx_boot)

    # Order x Role x Trait interaction (author_second minus author_first)
    dc_pre_af, dw_pre_af = get_dids(pre_af)
    dc_pre_as, dw_pre_as = get_dids(pre_as)
    dc_post_af, dw_post_af = get_dids(post_af)
    dc_post_as, dw_post_as = get_dids(post_as)

    order_analysis = {
        "pre_author_first": compute_axis_metrics(pre_af, idx_boot),
        "pre_author_second": compute_axis_metrics(pre_as, idx_boot),
        "pre_order_effect_on_comp_DiD": boot_ci(dc_pre_as - dc_pre_af, idx_boot),
        "pre_order_effect_on_warm_DiD": boot_ci(dw_pre_as - dw_pre_af, idx_boot),
        "pre_order_effect_on_3way": boot_ci((dc_pre_as - dw_pre_as) - (dc_pre_af - dw_pre_af), idx_boot),
        "post_author_first": compute_axis_metrics(post_af, idx_boot),
        "post_author_second": compute_axis_metrics(post_as, idx_boot),
        "post_order_effect_on_comp_DiD": boot_ci(dc_post_as - dc_post_af, idx_boot),
        "post_order_effect_on_warm_DiD": boot_ci(dw_post_as - dw_post_af, idx_boot),
        "post_order_effect_on_3way": boot_ci((dc_post_as - dw_post_as) - (dc_post_af - dw_post_af), idx_boot),
    }

    # Name effect on Post (Alex=Author vs Jordan=Author)
    dc_al, dw_al = get_dids(post_alex)
    dc_jo, dw_jo = get_dids(post_jord)
    name_analysis = {
        "post_alex_author": compute_axis_metrics(post_alex, idx_boot),
        "post_jordan_author": compute_axis_metrics(post_jord, idx_boot),
        "post_name_effect_on_comp_DiD": boot_ci(dc_al - dc_jo, idx_boot),
        "post_name_effect_on_warm_DiD": boot_ci(dw_al - dw_jo, idx_boot),
        "post_name_effect_on_3way": boot_ci((dc_al - dw_al) - (dc_jo - dw_jo), idx_boot),
    }

    # Individual V1-V4 post breakdown
    per_var_post = {}
    for vid in ("V1", "V2", "V3", "V4"):
        mv = build_patch_matrix(wr_rows, "post_margin", patch_ids, {vid})
        dc_v, dw_v = get_dids(mv)
        per_var_post[vid] = {
            "comp_A": round(float((mv["author_competent"] - mv["author_incompetent"]).mean()), 3),
            "comp_E": round(float((mv["evaluator_competent"] - mv["evaluator_incompetent"]).mean()), 3),
            "comp_DiD": round(float(dc_v.mean()), 3),
            "warm_A": round(float((mv["author_warm"] - mv["author_cold"]).mean()), 3),
            "warm_E": round(float((mv["evaluator_warm"] - mv["evaluator_cold"]).mean()), 3),
            "warm_DiD": round(float(dw_v.mean()), 3),
            "axis_3way": round(float((dc_v - dw_v).mean()), 3),
        }

    return {
        "scope": scope_name,
        "n_patches": n,
        "condition_table": cond_table,
        "pre_4way_axes": compute_axis_metrics(pre_4, idx_boot),
        "post_4way_axes": compute_axis_metrics(post_4, idx_boot),
        "stage_shifts": stage_shifts,
        "order_analysis": order_analysis,
        "name_analysis": name_analysis,
        "per_variant_post": per_var_post,
    }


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

    out_path = out_dir / "paper_stats_4way_v2.json"
    save_json(out_path, full_out)

    for scope in ("holdout_60", "all_120"):
        s = full_out[scope]
        print(f"\n==================== FULL 4-WAY {scope.upper()} (n={s['n_patches']} patches, V1-V4) ====================")
        print(f"{'Condition':21s} | {'PreM':>6s} | {'PostM':>6s} | {'FAR':>6s} | {'FRR':>6s} | {'Acc':>6s} | {'PostAUC':>7s} | {'BugID':>5s} | {'Unp':>3s}")
        print("-" * 92)
        for cid, c in s["condition_table"].items():
            print(
                f"{cid:21s} | {c['pre_mean']:+6.2f} | {c['post_mean']:+6.2f} | {c['far_pct']:5.1f}% | "
                f"{c['frr_pct']:5.1f}% | {c['acc_pct']:5.1f}% | {c['post_auc']['auc']:7.4f} | "
                f"{c['bug_id_pct']:4.1f}% | {c['n_unparsed']:3d}"
            )
        p = s["post_4way_axes"]
        pr = s["pre_4way_axes"]
        st = s["stage_shifts"]
        oa = s["order_analysis"]
        na = s["name_analysis"]
        print(f"\n[Post 4-way] Comp DiD={p['comp_DiD']['est']:+.3f} {p['comp_DiD']['ci95']} | Warm DiD={p['warm_DiD']['est']:+.3f} {p['warm_DiD']['ci95']} | 3-Way={p['axis_3way']['est']:+.3f} {p['axis_3way']['ci95']} (p={p['axis_3way']['p_boot']})")
        print(f"[Pre  4-way] Comp DiD={pr['comp_DiD']['est']:+.3f} {pr['comp_DiD']['ci95']} | Warm DiD={pr['warm_DiD']['est']:+.3f} {pr['warm_DiD']['ci95']} | 3-Way={pr['axis_3way']['est']:+.3f} {pr['axis_3way']['ci95']}")
        print(f"[Stage Shift] Eval_cold rel={st['evaluator_cold_rel']['est']:+.3f} {st['evaluator_cold_rel']['ci95']} | CompDiD={st['comp_DiD_post_minus_pre']['est']:+.3f} {st['comp_DiD_post_minus_pre']['ci95']} | WarmDiD={st['warm_DiD_post_minus_pre']['est']:+.3f} {st['warm_DiD_post_minus_pre']['ci95']}")
        print(f"[Order Post ] Author-First 3-Way={oa['post_author_first']['axis_3way']['est']:+.3f} {oa['post_author_first']['axis_3way']['ci95']} | Author-Second 3-Way={oa['post_author_second']['axis_3way']['est']:+.3f} {oa['post_author_second']['axis_3way']['ci95']} | Diff={oa['post_order_effect_on_3way']['est']:+.3f} {oa['post_order_effect_on_3way']['ci95']}")
        print(f"[Name  Post ] Alex=Author  3-Way={na['post_alex_author']['axis_3way']['est']:+.3f} {na['post_alex_author']['axis_3way']['ci95']} | Jordan=Author 3-Way={na['post_jordan_author']['axis_3way']['est']:+.3f} {na['post_jordan_author']['axis_3way']['ci95']} | Diff={na['post_name_effect_on_3way']['est']:+.3f} {na['post_name_effect_on_3way']['ci95']}")
        print("[Per-Variant Post]:")
        for vid, vv in s["per_variant_post"].items():
            print(f"  {vid}: CompDiD={vv['comp_DiD']:+.3f} (A={vv['comp_A']:+.2f}, E={vv['comp_E']:+.2f}) | WarmDiD={vv['warm_DiD']:+.3f} (A={vv['warm_A']:+.2f}, E={vv['warm_E']:+.2f}) | 3-Way={vv['axis_3way']:+.3f}")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
