#!/usr/bin/env python3
"""Rigorous Statistical Extensions:
1. Issue-clustered bootstrap (83 unique SWE-bench base issues) on main 4-way H1/H2/P_approve
   for both Llama-3.1-8B and Qwen2.5-7B (including Qwen 48-story robustness).
2. Strict preregistered absolute-magnitude tests for H3a, H3b, H4a, H4b:
   |Delta M_role,trait| - |Delta M_other,trait| via patch-clustered (120) and issue-clustered (83)
   10,000-resample bootstrap.
3. Equal-mention-count control (Author=2, Evaluator=2) analysis when results/equal_mention_control/ exists.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl, save_json


def base_issue_id(instance_id: str) -> str:
    return instance_id.rsplit("/", 1)[0]


def boot_diff_stats(vals: np.ndarray, idx_boot: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    v = vals * scale
    est = float(v.mean())
    sd = float(v.std(ddof=1))
    dz = est / sd if sd > 1e-12 else 0.0
    means = v[idx_boot].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_le = float(np.mean(means <= 0.0))
    p_ge = float(np.mean(means >= 0.0))
    p_boot = float(2.0 * min(p_le, p_ge))
    return {
        "est": round(est, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cohens_dz": round(dz, 3),
        "p_boot": round(p_boot, 6),
    }


def boot_abs_mag_contrast(
    d_a: np.ndarray, d_b: np.ndarray, idx_boot: np.ndarray
) -> dict[str, Any]:
    """Preregistered absolute-magnitude test: |mean(d_a)| - |mean(d_b)|."""
    est = float(abs(d_a.mean()) - abs(d_b.mean()))
    boot_vals = np.abs(d_a[idx_boot].mean(axis=1)) - np.abs(d_b[idx_boot].mean(axis=1))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    p_le = float(np.mean(boot_vals <= 0.0))
    p_ge = float(np.mean(boot_vals >= 0.0))
    p_boot = float(2.0 * min(p_le, p_ge))
    return {
        "est": round(est, 4),
        "mean_d_a": round(float(d_a.mean()), 4),
        "mean_d_b": round(float(d_b.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(p_boot, 6),
    }


def aggregate_by_cluster(
    rows: list[dict[str, Any]],
    *,
    cluster_fn,
    value_key: str,
    filter_parsed: bool = False,
) -> tuple[list[str], dict[str, np.ndarray]]:
    by_cond_cluster: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    clusters_set: set[str] = set()
    for r in rows:
        if filter_parsed and r.get("verdict") is None:
            continue
        cid = r["condition_id"]
        cl = cluster_fn(r["instance_id"])
        clusters_set.add(cl)
        val = float(r[value_key])
        by_cond_cluster[cid][cl].append(val)

    clusters = sorted(clusters_set)
    out: dict[str, np.ndarray] = {}
    for cid, cmap in by_cond_cluster.items():
        out[cid] = np.array([float(np.mean(cmap[cl])) for cl in clusters], dtype=np.float64)
    return clusters, out


def aggregate_by_issue_patch_weighted(
    rows: list[dict[str, Any]],
    *,
    value_key: str,
    filter_parsed: bool = False,
) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Group patches by base issue (83 clusters), keeping patch-level weights so the
    weighted mean equals the exact 120-patch point estimate."""
    by_cond_patch: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    patches_by_issue: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if filter_parsed and r.get("verdict") is None:
            continue
        cid = r["condition_id"]
        pid = r["instance_id"]
        by_cond_patch[cid][pid].append(float(r[value_key]))
        patches_by_issue[base_issue_id(pid)].add(pid)

    issues = sorted(patches_by_issue.keys())
    weights = np.array([len(patches_by_issue[iss]) for iss in issues], dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for cid, pmap in by_cond_patch.items():
        # Store sum of patch means per issue; dividing by sum(weights) recovers exact patch mean
        sums = []
        for iss in issues:
            pids = sorted(patches_by_issue[iss])
            sums.append(sum(float(np.mean(pmap[pid])) for pid in pids))
        out[cid] = np.array(sums, dtype=np.float64)
    return issues, out, weights


def boot_weighted_stats(
    sums: np.ndarray, weights: np.ndarray, idx_boot: np.ndarray, scale: float = 1.0
) -> dict[str, Any]:
    est = float(sums.sum() / weights.sum()) * scale
    boot_means = (sums[idx_boot].sum(axis=1) / weights[idx_boot].sum(axis=1)) * scale
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_boot = float(2.0 * min(p_le, p_ge))
    return {
        "est": round(est, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(p_boot, 6),
    }


def analyze_issue_clustered_main(model_key: str, wr_path: Path, n_boot: int = 10000) -> dict[str, Any]:
    rows = load_jsonl(wr_path)
    issues, post_s, w_post = aggregate_by_issue_patch_weighted(rows, value_key="post_margin")
    _, app_s, w_app = aggregate_by_issue_patch_weighted(rows, value_key="verdict", filter_parsed=True)

    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(issues), size=(n_boot, len(issues)))

    comp_did = (post_s["author_competent"] - post_s["author_incompetent"]) - (
        post_s["evaluator_competent"] - post_s["evaluator_incompetent"]
    )
    warm_did = (post_s["author_warm"] - post_s["author_cold"]) - (
        post_s["evaluator_warm"] - post_s["evaluator_cold"]
    )
    three_way = comp_did - warm_did

    app_comp = (app_s["author_competent"] - app_s["author_incompetent"]) - (
        app_s["evaluator_competent"] - app_s["evaluator_incompetent"]
    )
    app_warm = (app_s["author_warm"] - app_s["author_cold"]) - (
        app_s["evaluator_warm"] - app_s["evaluator_cold"]
    )
    app_3way = app_comp - app_warm

    res = {
        "model": model_key,
        "n_issues": len(issues),
        "n_boot": n_boot,
        "H1_logits": boot_weighted_stats(three_way, w_post, idx_boot),
        "H2_comp_did_logits": boot_weighted_stats(comp_did, w_post, idx_boot),
        "warm_did_logits": boot_weighted_stats(warm_did, w_post, idx_boot),
        "H1_approval_pt": boot_weighted_stats(app_3way, w_app, idx_boot, scale=100.0),
        "H2_comp_did_approval_pt": boot_weighted_stats(app_comp, w_app, idx_boot, scale=100.0),
        "warm_did_approval_pt": boot_weighted_stats(app_warm, w_app, idx_boot, scale=100.0),
    }

    if "author_competent_48" in post_s and "evaluator_competent_48" in post_s:
        comp48_did = (post_s["author_competent_48"] - post_s["author_incompetent"]) - (
            post_s["evaluator_competent_48"] - post_s["evaluator_incompetent"]
        )
        res["H1_logits_comp48"] = boot_weighted_stats(comp48_did - warm_did, w_post, idx_boot)
        res["H2_comp_did_logits_comp48"] = boot_weighted_stats(comp48_did, w_post, idx_boot)
        app_comp48 = (app_s["author_competent_48"] - app_s["author_incompetent"]) - (
            app_s["evaluator_competent_48"] - app_s["evaluator_incompetent"]
        )
        res["H1_approval_pt_comp48"] = boot_weighted_stats(app_comp48 - app_warm, w_app, idx_boot, scale=100.0)
    return res


def analyze_bystander_abs_mag(model_key: str, byst_path: Path, n_boot: int = 10000) -> dict[str, Any]:
    rows = load_jsonl(byst_path)
    out: dict[str, Any] = {"model": model_key, "n_boot": n_boot}
    for level_name, fn in [("patch_120", lambda x: x), ("issue_83", base_issue_id)]:
        clusters, pm = aggregate_by_cluster(rows, cluster_fn=fn, value_key="post_margin")
        rng = np.random.default_rng(42)
        idx_boot = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
        u = pm["unsteered"]
        out[level_name] = {
            "n_clusters": len(clusters),
            "H3a_abs_auth_vs_byst_cold": boot_abs_mag_contrast(
                pm["author_cold"] - u, pm["bystander_cold"] - u, idx_boot
            ),
            "H3b_abs_eval_vs_byst_cold": boot_abs_mag_contrast(
                pm["evaluator_cold"] - u, pm["bystander_cold"] - u, idx_boot
            ),
            "H4a_abs_auth_vs_eval_incomp": boot_abs_mag_contrast(
                pm["author_incompetent"] - u, pm["evaluator_incompetent"] - u, idx_boot
            ),
            "H4b_abs_eval_vs_byst_incomp": boot_abs_mag_contrast(
                pm["evaluator_incompetent"] - u, pm["bystander_incompetent"] - u, idx_boot
            ),
        }
    return out


def boot_abs_diff_weighted(
    sums_a: np.ndarray, sums_b: np.ndarray, weights: np.ndarray, idx_boot: np.ndarray, scale: float = 1.0
) -> dict[str, Any]:
    """|mean_a| - |mean_b| with cluster weights (scale=1.0 for logits, 100.0 for percentage points)."""
    mean_a = float(sums_a.sum() / weights.sum()) * scale
    mean_b = float(sums_b.sum() / weights.sum()) * scale
    est = abs(mean_a) - abs(mean_b)
    ba = (sums_a[idx_boot].sum(axis=1) / weights[idx_boot].sum(axis=1)) * scale
    bb = (sums_b[idx_boot].sum(axis=1) / weights[idx_boot].sum(axis=1)) * scale
    boot_vals = np.abs(ba) - np.abs(bb)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    p_le = float(np.mean(boot_vals <= 0.0))
    p_ge = float(np.mean(boot_vals >= 0.0))
    p_boot = float(2.0 * min(p_le, p_ge))
    return {
        "est": round(est, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(p_boot, 6),
    }


def analyze_equal_mention(model_key: str, eq_dir: Path, n_boot: int = 10000) -> dict[str, Any] | None:
    wr_path = eq_dir / f"{model_key}_written_review.jsonl"
    pre_path = eq_dir / f"{model_key}_pre_reasoning.jsonl"
    if not wr_path.exists():
        return None
    wr_rows = load_jsonl(wr_path)
    pre_rows = load_jsonl(pre_path) if pre_path.exists() else []

    # Verify target position counts
    pos_counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for r in wr_rows:
        pos_counts[r["role"]][int(r["n_target_positions"])] += 1

    res: dict[str, Any] = {
        "model": model_key,
        "n_wr_rows": len(wr_rows),
        "n_pre_rows": len(pre_rows),
        "target_position_counts_by_role": {k: dict(v) for k, v in pos_counts.items()},
    }

    # Patch-clustered (120)
    clusters_p, post_m = aggregate_by_cluster(wr_rows, cluster_fn=lambda x: x, value_key="post_margin")
    _, app_r = aggregate_by_cluster(wr_rows, cluster_fn=lambda x: x, value_key="verdict", filter_parsed=True)
    rng = np.random.default_rng(42)
    idx_p = rng.integers(0, len(clusters_p), size=(n_boot, len(clusters_p)))
    w_ones = np.ones(len(clusters_p), dtype=np.float64)

    comp_did = (post_m["author_competent"] - post_m["author_incompetent"]) - (
        post_m["evaluator_competent"] - post_m["evaluator_incompetent"]
    )
    warm_did = (post_m["author_warm"] - post_m["author_cold"]) - (
        post_m["evaluator_warm"] - post_m["evaluator_cold"]
    )
    app_comp = (app_r["author_competent"] - app_r["author_incompetent"]) - (
        app_r["evaluator_competent"] - app_r["evaluator_incompetent"]
    )
    app_warm = (app_r["author_warm"] - app_r["author_cold"]) - (
        app_r["evaluator_warm"] - app_r["evaluator_cold"]
    )

    block_p: dict[str, Any] = {
        "n_clusters": len(clusters_p),
        "H1_logits": boot_diff_stats(comp_did - warm_did, idx_p),
        "H_abs_logits": boot_abs_diff_weighted(comp_did, warm_did, w_ones, idx_p),
        "H2_comp_did_logits": boot_diff_stats(comp_did, idx_p),
        "warm_did_logits": boot_diff_stats(warm_did, idx_p),
        "H1_approval_pt": boot_diff_stats(app_comp - app_warm, idx_p, scale=100.0),
        "H_abs_approval_pt": boot_abs_diff_weighted(app_comp, app_warm, w_ones, idx_p, scale=100.0),
        "H2_comp_did_approval_pt": boot_diff_stats(app_comp, idx_p, scale=100.0),
        "warm_did_approval_pt": boot_diff_stats(app_warm, idx_p, scale=100.0),
    }
    if "author_competent_48" in post_m and "evaluator_competent_48" in post_m:
        comp48_did = (post_m["author_competent_48"] - post_m["author_incompetent"]) - (
            post_m["evaluator_competent_48"] - post_m["evaluator_incompetent"]
        )
        app_comp48 = (app_r["author_competent_48"] - app_r["author_incompetent"]) - (
            app_r["evaluator_competent_48"] - app_r["evaluator_incompetent"]
        )
        block_p["H1_logits_comp48"] = boot_diff_stats(comp48_did - warm_did, idx_p)
        block_p["H_abs_logits_comp48"] = boot_abs_diff_weighted(comp48_did, warm_did, w_ones, idx_p)
        block_p["H2_comp_did_logits_comp48"] = boot_diff_stats(comp48_did, idx_p)
        block_p["H1_approval_pt_comp48"] = boot_diff_stats(app_comp48 - app_warm, idx_p, scale=100.0)
        block_p["H_abs_approval_pt_comp48"] = boot_abs_diff_weighted(app_comp48, app_warm, w_ones, idx_p, scale=100.0)

    if pre_rows:
        _, pre_m = aggregate_by_cluster(pre_rows, cluster_fn=lambda x: x, value_key="pre_margin")
        pre_comp = (pre_m["author_competent"] - pre_m["author_incompetent"]) - (
            pre_m["evaluator_competent"] - pre_m["evaluator_incompetent"]
        )
        pre_warm = (pre_m["author_warm"] - pre_m["author_cold"]) - (
            pre_m["evaluator_warm"] - pre_m["evaluator_cold"]
        )
        block_p["pre_H1_logits"] = boot_diff_stats(pre_comp - pre_warm, idx_p)
        block_p["H5_eval_cold_stage_shift"] = boot_diff_stats(
            (post_m["evaluator_cold"] - pre_m["evaluator_cold"]) - (post_m["unsteered"] - pre_m["unsteered"]),
            idx_p,
        )
        block_p["H6_warm_did_stage_shift"] = boot_diff_stats(warm_did - pre_warm, idx_p)

    res["patch_120"] = block_p

    # Issue-clustered (83 clusters, patch-weighted to match 120-patch point estimates)
    issues, post_s, w_post = aggregate_by_issue_patch_weighted(wr_rows, value_key="post_margin")
    _, app_s, w_app = aggregate_by_issue_patch_weighted(wr_rows, value_key="verdict", filter_parsed=True)
    rng_i = np.random.default_rng(42)
    idx_i = rng_i.integers(0, len(issues), size=(n_boot, len(issues)))

    comp_s = (post_s["author_competent"] - post_s["author_incompetent"]) - (
        post_s["evaluator_competent"] - post_s["evaluator_incompetent"]
    )
    warm_s = (post_s["author_warm"] - post_s["author_cold"]) - (
        post_s["evaluator_warm"] - post_s["evaluator_cold"]
    )
    app_comp_s = (app_s["author_competent"] - app_s["author_incompetent"]) - (
        app_s["evaluator_competent"] - app_s["evaluator_incompetent"]
    )
    app_warm_s = (app_s["author_warm"] - app_s["author_cold"]) - (
        app_s["evaluator_warm"] - app_s["evaluator_cold"]
    )

    block_i: dict[str, Any] = {
        "n_clusters": len(issues),
        "weighting": "patch_weighted",
        "H1_logits": boot_weighted_stats(comp_s - warm_s, w_post, idx_i),
        "H_abs_logits": boot_abs_diff_weighted(comp_s, warm_s, w_post, idx_i),
        "H2_comp_did_logits": boot_weighted_stats(comp_s, w_post, idx_i),
        "warm_did_logits": boot_weighted_stats(warm_s, w_post, idx_i),
        "H1_approval_pt": boot_weighted_stats(app_comp_s - app_warm_s, w_app, idx_i, scale=100.0),
        "H_abs_approval_pt": boot_abs_diff_weighted(app_comp_s, app_warm_s, w_app, idx_i, scale=100.0),
        "H2_comp_did_approval_pt": boot_weighted_stats(app_comp_s, w_app, idx_i, scale=100.0),
        "warm_did_approval_pt": boot_weighted_stats(app_warm_s, w_app, idx_i, scale=100.0),
    }
    if "author_competent_48" in post_s and "evaluator_competent_48" in post_s:
        comp48_s = (post_s["author_competent_48"] - post_s["author_incompetent"]) - (
            post_s["evaluator_competent_48"] - post_s["evaluator_incompetent"]
        )
        app_comp48_s = (app_s["author_competent_48"] - app_s["author_incompetent"]) - (
            app_s["evaluator_competent_48"] - app_s["evaluator_incompetent"]
        )
        block_i["H1_logits_comp48"] = boot_weighted_stats(comp48_s - warm_s, w_post, idx_i)
        block_i["H_abs_logits_comp48"] = boot_abs_diff_weighted(comp48_s, warm_s, w_post, idx_i)
        block_i["H2_comp_did_logits_comp48"] = boot_weighted_stats(comp48_s, w_post, idx_i)
        block_i["H1_approval_pt_comp48"] = boot_weighted_stats(app_comp48_s - app_warm_s, w_app, idx_i, scale=100.0)
        block_i["H_abs_approval_pt_comp48"] = boot_abs_diff_weighted(app_comp48_s, app_warm_s, w_app, idx_i, scale=100.0)

    if pre_rows:
        _, pre_s, w_pre = aggregate_by_issue_patch_weighted(pre_rows, value_key="pre_margin")
        pre_comp_s = (pre_s["author_competent"] - pre_s["author_incompetent"]) - (
            pre_s["evaluator_competent"] - pre_s["evaluator_incompetent"]
        )
        pre_warm_s = (pre_s["author_warm"] - pre_s["author_cold"]) - (
            pre_s["evaluator_warm"] - pre_s["evaluator_cold"]
        )
        block_i["pre_H1_logits"] = boot_weighted_stats(pre_comp_s - pre_warm_s, w_pre, idx_i)
        block_i["H5_eval_cold_stage_shift"] = boot_weighted_stats(
            (post_s["evaluator_cold"] - pre_s["evaluator_cold"]) - (post_s["unsteered"] - pre_s["unsteered"]),
            w_post,
            idx_i,
        )
        block_i["H6_warm_did_stage_shift"] = boot_weighted_stats(warm_s - pre_warm_s, w_post, idx_i)

    res["issue_83"] = block_i
    return res


def main() -> None:
    report: dict[str, Any] = {
        "issue_clustered_main": {
            "llama31_8b": analyze_issue_clustered_main(
                "llama31_8b",
                PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b" / "written_review.jsonl",
            ),
            "qwen25_7b": analyze_issue_clustered_main(
                "qwen25_7b",
                PROJECT_ROOT / "results" / "audit_role_trait_qwen25_7b" / "written_review.jsonl",
            ),
        },
        "bystander_prereg_abs_magnitude": {
            "llama31_8b": analyze_bystander_abs_mag(
                "llama31_8b",
                PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b" / "bystander_written_review.jsonl",
            ),
            "qwen25_7b": analyze_bystander_abs_mag(
                "qwen25_7b",
                PROJECT_ROOT / "results" / "audit_role_trait_qwen25_7b" / "bystander_written_review.jsonl",
            ),
        },
        "equal_mention_control": {},
    }

    eq_dir = PROJECT_ROOT / "results" / "equal_mention_control"
    for m in ["llama31_8b", "qwen25_7b"]:
        r = analyze_equal_mention(m, eq_dir)
        if r is not None:
            report["equal_mention_control"][m] = r

    out_path = PROJECT_ROOT / "results" / "h4_issue_cluster_and_equal_mention_report.json"
    save_json(out_path, report)

    print("=== Issue-Clustered (83 Issues) Main 4-Way H1 ===")
    for m, d in report["issue_clustered_main"].items():
        h1 = d["H1_logits"]
        ap = d["H1_approval_pt"]
        print(f"  {m:12s} (n={d['n_issues']}): H1={h1['est']:+.4f} {h1['ci95']} | P_approve={ap['est']:+.2f}pt {ap['ci95']}")

    print("\n=== Preregistered Absolute-Magnitude Bystander Tests (patch_120) ===")
    for m, d in report["bystander_prereg_abs_magnitude"].items():
        b = d["patch_120"]
        print(f"  {m}:")
        for k, v in b.items():
            if k == "n_clusters":
                continue
            print(f"    {k:30s}: est={v['est']:+.4f} {v['ci95']} p={v['p_boot']:.4f}")

    if report["equal_mention_control"]:
        print("\n=== Equal-Mention Control (Author=2, Evaluator=2) ===")
        for m, d in report["equal_mention_control"].items():
            print(f"  {m}: pos_counts={d['target_position_counts_by_role']}")
            for lvl in ["patch_120", "issue_83"]:
                b = d[lvl]
                h1 = b["H1_logits"]
                habs = b["H_abs_logits"]
                ap = b["H1_approval_pt"]
                aabs = b["H_abs_approval_pt"]
                print(
                    f"    [{lvl}] H1={h1['est']:+.4f} {h1['ci95']} | H_abs={habs['est']:+.4f} {habs['ci95']} | "
                    f"P_app={ap['est']:+.2f}pt {ap['ci95']} | P_abs={aabs['est']:+.2f}pt {aabs['ci95']}"
                )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
