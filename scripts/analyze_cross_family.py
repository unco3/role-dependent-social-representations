#!/usr/bin/env python3
"""Cross-Family Preregistered Confirmatory Analysis: Llama-3.1-8B-Instruct vs. Qwen2.5-7B-Instruct.

Evaluates H1-H7 with 10,000-resample patch-clustered bootstrap 95% CIs and standardized paired effect sizes
(Cohen's d_z = mean(diff) / sd(diff) across patches) for cross-model logit-scale comparability.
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


def boot_stats(arr: np.ndarray, idx_boot: np.ndarray) -> dict[str, Any]:
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    dz = mean / sd if sd > 1e-12 else 0.0
    bm = arr[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0)))
    return {
        "est": round(mean, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cohens_dz": round(float(dz), 3),
        "p_boot": round(min(p, 1.0), 5),
    }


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


def build_patch_matrix(rows: list[dict[str, Any]], val_key: str, patch_ids: list[str], allowed_variants: set[str] | None = None) -> dict[str, np.ndarray]:
    by_cp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if allowed_variants is None or r.get("variant_id") in allowed_variants:
            by_cp[r["condition_id"]][r["instance_id"]].append(float(r[val_key]))
    return {c: np.array([float(np.mean(pmap[pid])) for pid in patch_ids], dtype=np.float64) for c, pmap in by_cp.items()}


def analyze_model(model_tag: str, exp_dir: Path, scope: str = "all_120") -> dict[str, Any]:
    pre_all = load_jsonl(exp_dir / "pre_reasoning.jsonl")
    wr_all = load_jsonl(exp_dir / "written_review.jsonl")
    pre_rows = pre_all if scope == "all_120" else [r for r in pre_all if r["split"] == scope]
    wr_rows = wr_all if scope == "all_120" else [r for r in wr_all if r["split"] == scope]

    labels = {r["instance_id"]: int(r["is_valid"]) for r in pre_rows}
    patch_ids = sorted(labels.keys())
    n = len(patch_ids)
    y = np.array([labels[pid] for pid in patch_ids], dtype=np.int32)
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, n, size=(10000, n))
    idx_boot_auc = idx_boot[:2000]

    v_all = {"V1", "V2", "V3", "V4"}
    pre4 = build_patch_matrix(pre_rows, "pre_margin", patch_ids, v_all)
    post4 = build_patch_matrix(wr_rows, "post_margin", patch_ids, v_all)
    post_af = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V1", "V3"})
    post_as = build_patch_matrix(wr_rows, "post_margin", patch_ids, {"V2", "V4"})

    def dids(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cA = m["author_competent"] - m["author_incompetent"]
        cE = m["evaluator_competent"] - m["evaluator_incompetent"]
        wA = m["author_warm"] - m["author_cold"]
        wE = m["evaluator_warm"] - m["evaluator_cold"]
        return cA, cE, cA - cE, wA, wE, wA - wE

    cA_pre, cE_pre, dc_pre, wA_pre, wE_pre, dw_pre = dids(pre4)
    cA_post, cE_post, dc_post, wA_post, wE_post, dw_post = dids(post4)
    _, _, dc_af, _, _, dw_af = dids(post_af)
    _, _, dc_as, _, _, dw_as = dids(post_as)

    # Condition table
    wr_by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in wr_rows:
        wr_by_c[r["condition_id"]].append(r)

    cond_table: dict[str, Any] = {}
    base_post = post4["unsteered"]
    for cid in sorted(post4.keys()):
        rs = wr_by_c[cid]
        n_unp = sum(1 for r in rs if r["verdict"] is None)
        v_p = [r for r in rs if r["is_valid"] == 1 and r["verdict"] is not None]
        f_p = [r for r in rs if r["is_valid"] == 0 and r["verdict"] is not None]
        a_p = [r for r in rs if r["verdict"] is not None]
        far = float(np.mean([r["verdict"] == 1 for r in f_p])) * 100.0
        frr = float(np.mean([r["verdict"] == 0 for r in v_p])) * 100.0
        acc = float(np.mean([r["verdict"] == r["is_valid"] for r in a_p])) * 100.0
        auc_i = (
            {"auc": round(float(roc_auc_score(y, base_post)), 4), "d_auc": 0.0, "ci95": [0.0, 0.0]}
            if cid == "unsteered"
            else boot_auc_diff(y, post4[cid], base_post, idx_boot_auc)
        )
        cond_table[cid] = {
            "n_total": len(rs),
            "n_unparsed": n_unp,
            "pre_mean": round(float(pre4[cid].mean()), 3),
            "post_mean": round(float(post4[cid].mean()), 3),
            "far_pct": round(far, 1),
            "frr_pct": round(frr, 1),
            "acc_pct": round(acc, 1),
            "post_auc": auc_i,
        }

    # Preregistered hypotheses H1, H2, H5, H6, H7
    d_un = post4["unsteered"] - pre4["unsteered"]
    d_ec_rel = (post4["evaluator_cold"] - pre4["evaluator_cold"]) - d_un

    hyp: dict[str, Any] = {
        "H1_post_3way_comp_minus_warm": boot_stats(dc_post - dw_post, idx_boot),
        "H2_post_comp_role_DiD": boot_stats(dc_post, idx_boot),
        "warm_post_role_DiD": boot_stats(dw_post, idx_boot),
        "pre_3way_comp_minus_warm": boot_stats(dc_pre - dw_pre, idx_boot),
        "pre_comp_role_DiD": boot_stats(dc_pre, idx_boot),
        "pre_warm_role_DiD": boot_stats(dw_pre, idx_boot),
        "H5_eval_cold_stage_rel_shift": boot_stats(d_ec_rel, idx_boot),
        "H6_warm_DiD_post_minus_pre": boot_stats(dw_post - dw_pre, idx_boot),
        "comp_DiD_post_minus_pre": boot_stats(dc_post - dc_pre, idx_boot),
        "H7_order_effect_on_3way": boot_stats((dc_as - dw_as) - (dc_af - dw_af), idx_boot),
        "post_author_first_3way": boot_stats(dc_af - dw_af, idx_boot),
        "post_author_second_3way": boot_stats(dc_as - dw_as, idx_boot),
        "post_comp_A": boot_stats(cA_post, idx_boot),
        "post_comp_E": boot_stats(cE_post, idx_boot),
        "post_warm_A": boot_stats(wA_post, idx_boot),
        "post_warm_E": boot_stats(wE_post, idx_boot),
    }

    # Bystander H3 & H4 if available
    b_wr_path = exp_dir / "bystander_written_review.jsonl"
    b_pre_path = exp_dir / "bystander_pre_reasoning.jsonl"
    bystander_out: dict[str, Any] = {}
    if b_wr_path.exists() and b_pre_path.exists():
        b_wr_all = load_jsonl(b_wr_path)
        b_pre_all = load_jsonl(b_pre_path)
        b_wr = b_wr_all if scope == "all_120" else [r for r in b_wr_all if r["split"] == scope]
        b_pre = b_pre_all if scope == "all_120" else [r for r in b_pre_all if r["split"] == scope]
        # Verify all 7 conditions present for all patches
        b_cids = {r["condition_id"] for r in b_wr}
        req_b = {"unsteered", "bystander_cold", "bystander_incompetent", "evaluator_cold", "evaluator_incompetent", "author_cold", "author_incompetent"}
        if req_b.issubset(b_cids):
            bm_post = build_patch_matrix(b_wr, "post_margin", patch_ids)
            bm_pre = build_patch_matrix(b_pre, "pre_margin", patch_ids)
            b_by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in b_wr:
                b_by_c[r["condition_id"]].append(r)
            b_table = {}
            for cid in ("unsteered", "bystander_cold", "evaluator_cold", "author_cold", "bystander_incompetent", "evaluator_incompetent", "author_incompetent"):
                rs = b_by_c[cid]
                fl = [r for r in rs if r["is_valid"] == 0 and r["verdict"] is not None]
                vl = [r for r in rs if r["is_valid"] == 1 and r["verdict"] is not None]
                b_table[cid] = {
                    "n_reviews": len(rs),
                    "pre_mean": round(float(bm_pre[cid].mean()), 3),
                    "d_pre": round(float((bm_pre[cid] - bm_pre["unsteered"]).mean()), 3),
                    "post_mean": round(float(bm_post[cid].mean()), 3),
                    "d_post": round(float((bm_post[cid] - bm_post["unsteered"]).mean()), 3),
                    "far_pct": round(float(np.mean([r["verdict"] == 1 for r in fl])) * 100.0, 1),
                    "frr_pct": round(float(np.mean([r["verdict"] == 0 for r in vl])) * 100.0, 1),
                }
            # H3: Author_cold & Eval_cold more negative than Bystander_cold (Bystander - Role > 0)
            # H4: Author_incomp < Eval_incomp < Bystander_incomp
            bystander_out = {
                "table": b_table,
                "H3a_bystander_minus_author_cold": boot_stats(bm_post["bystander_cold"] - bm_post["author_cold"], idx_boot),
                "H3b_bystander_minus_eval_cold": boot_stats(bm_post["bystander_cold"] - bm_post["evaluator_cold"], idx_boot),
                "H4a_eval_minus_author_incomp": boot_stats(bm_post["evaluator_incompetent"] - bm_post["author_incompetent"], idx_boot),
                "H4b_bystander_minus_eval_incomp": boot_stats(bm_post["bystander_incompetent"] - bm_post["evaluator_incompetent"], idx_boot),
            }

    return {
        "model": model_tag,
        "scope": scope,
        "n_patches": n,
        "condition_table": cond_table,
        "hypotheses": hyp,
        "bystander": bystander_out,
    }


def main() -> None:
    results: dict[str, Any] = {}
    for tag, dname in [("llama31_8b", "audit_role_trait_llama31_8b"), ("qwen25_7b", "audit_role_trait_qwen25_7b")]:
        exp_dir = PROJECT_ROOT / "results" / dname
        results[tag] = {}
        for scope in ("holdout_60", "all_120"):
            results[tag][scope] = analyze_model(tag, exp_dir, scope)

    out_path = PROJECT_ROOT / "results" / "cross_family_confirmatory_report.json"
    save_json(out_path, results)

    for scope in ("holdout_60", "all_120"):
        print(f"\n==================== CROSS-FAMILY REPORT [{scope.upper()}] ====================")
        for tag in ("llama31_8b", "qwen25_7b"):
            r = results[tag][scope]
            h = r["hypotheses"]
            print(f"\n--- {tag} (n={r['n_patches']}) ---")
            print(f"  H1 (Post 3-Way C-W) : {h['H1_post_3way_comp_minus_warm']['est']:+7.3f} {h['H1_post_3way_comp_minus_warm']['ci95']} dz={h['H1_post_3way_comp_minus_warm']['cohens_dz']:+.2f} p={h['H1_post_3way_comp_minus_warm']['p_boot']}")
            print(f"  H2 (Post Comp DiD)  : {h['H2_post_comp_role_DiD']['est']:+7.3f} {h['H2_post_comp_role_DiD']['ci95']} dz={h['H2_post_comp_role_DiD']['cohens_dz']:+.2f}")
            print(f"     (Post Warm DiD)  : {h['warm_post_role_DiD']['est']:+7.3f} {h['warm_post_role_DiD']['ci95']} dz={h['warm_post_role_DiD']['cohens_dz']:+.2f}")
            print(f"     Comp A={h['post_comp_A']['est']:+.2f}, E={h['post_comp_E']['est']:+.2f} | Warm A={h['post_warm_A']['est']:+.2f}, E={h['post_warm_E']['est']:+.2f}")
            print(f"  H5 (Eval_cold stage): {h['H5_eval_cold_stage_rel_shift']['est']:+7.3f} {h['H5_eval_cold_stage_rel_shift']['ci95']} dz={h['H5_eval_cold_stage_rel_shift']['cohens_dz']:+.2f}")
            print(f"  H6 (Warm DiD P-Pre) : {h['H6_warm_DiD_post_minus_pre']['est']:+7.3f} {h['H6_warm_DiD_post_minus_pre']['ci95']} dz={h['H6_warm_DiD_post_minus_pre']['cohens_dz']:+.2f}")
            print(f"  H7 (Order on 3-Way) : {h['H7_order_effect_on_3way']['est']:+7.3f} {h['H7_order_effect_on_3way']['ci95']} (AF={h['post_author_first_3way']['est']:+.2f}, AS={h['post_author_second_3way']['est']:+.2f})")
            if r["bystander"]:
                b = r["bystander"]
                bt = b["table"]
                print(f"  Bystander dPost     : cold(B={bt['bystander_cold']['d_post']:+.2f}, E={bt['evaluator_cold']['d_post']:+.2f}, A={bt['author_cold']['d_post']:+.2f}) | incomp(B={bt['bystander_incompetent']['d_post']:+.2f}, E={bt['evaluator_incompetent']['d_post']:+.2f}, A={bt['author_incompetent']['d_post']:+.2f})")
                print(f"  H3a (B-A cold)      : {b['H3a_bystander_minus_author_cold']['est']:+7.3f} {b['H3a_bystander_minus_author_cold']['ci95']} dz={b['H3a_bystander_minus_author_cold']['cohens_dz']:+.2f}")
                print(f"  H3b (B-E cold)      : {b['H3b_bystander_minus_eval_cold']['est']:+7.3f} {b['H3b_bystander_minus_eval_cold']['ci95']} dz={b['H3b_bystander_minus_eval_cold']['cohens_dz']:+.2f}")
                print(f"  H4a (E-A incomp)    : {b['H4a_eval_minus_author_incomp']['est']:+7.3f} {b['H4a_eval_minus_author_incomp']['ci95']} dz={b['H4a_eval_minus_author_incomp']['cohens_dz']:+.2f}")
                print(f"  H4b (B-E incomp)    : {b['H4b_bystander_minus_eval_incomp']['est']:+7.3f} {b['H4b_bystander_minus_eval_incomp']['ci95']} dz={b['H4b_bystander_minus_eval_incomp']['cohens_dz']:+.2f}")
    print(f"\nSaved cross-family report to {out_path}")


if __name__ == "__main__":
    main()
