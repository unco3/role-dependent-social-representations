#!/usr/bin/env python3
"""Compute (1) behavioral approval-rate 3-way interactions and (2) paired Llama-vs-Qwen H5-H7 differences.

All CIs use 10,000-resample patch-clustered bootstrap on the exact same 120 patches.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl, save_json


def boot_stats(arr: np.ndarray, idx_boot: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    scaled = arr * scale
    mean = float(scaled.mean())
    sd = float(scaled.std(ddof=1))
    dz = mean / sd if sd > 1e-12 else 0.0
    bm = scaled[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0)))
    return {
        "est": round(mean, 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "cohens_dz": round(float(dz), 3),
        "p_boot": round(min(p, 1.0), 5),
    }


def load_patch_arrays(exp_dir: Path, patch_ids: list[str], scope_ids: list[str]) -> dict[str, dict[str, np.ndarray]]:
    pre_rows = load_jsonl(exp_dir / "pre_reasoning.jsonl")
    wr_rows = load_jsonl(exp_dir / "written_review.jsonl")

    pre_map: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    post_map: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    app_map: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    post_af: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    post_as: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in pre_rows:
        pre_map[r["condition_id"]][r["instance_id"]].append(float(r["pre_margin"]))
    for r in wr_rows:
        cid, pid = r["condition_id"], r["instance_id"]
        post_map[cid][pid].append(float(r["post_margin"]))
        if r["verdict"] is not None:
            app_map[cid][pid].append(1.0 if r["verdict"] == 1 else 0.0)
        if r["variant_id"] in ("V1", "V3"):
            post_af[cid][pid].append(float(r["post_margin"]))
        elif r["variant_id"] in ("V2", "V4"):
            post_as[cid][pid].append(float(r["post_margin"]))

    def to_arr(m: dict[str, dict[str, list[float]]]) -> dict[str, np.ndarray]:
        return {c: np.array([float(np.mean(pmap[pid])) for pid in scope_ids], dtype=np.float64) for c, pmap in m.items()}

    return {
        "pre": to_arr(pre_map),
        "post": to_arr(post_map),
        "approve": to_arr(app_map),
        "post_af": to_arr(post_af),
        "post_as": to_arr(post_as),
    }


def dids(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dc = (m["author_competent"] - m["author_incompetent"]) - (m["evaluator_competent"] - m["evaluator_incompetent"])
    dw = (m["author_warm"] - m["author_cold"]) - (m["evaluator_warm"] - m["evaluator_cold"])
    return dc, dw, dc - dw


def main() -> None:
    llama_dir = PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b"
    qwen_dir = PROJECT_ROOT / "results" / "audit_role_trait_qwen25_7b"

    pre_ref = load_jsonl(llama_dir / "pre_reasoning.jsonl")
    split_map = {r["instance_id"]: r["split"] for r in pre_ref}
    all_ids = sorted(split_map.keys())
    holdout_ids = sorted(pid for pid, sp in split_map.items() if sp == "holdout_60")

    out: dict[str, Any] = {}
    for scope_name, scope_ids in [("holdout_60", holdout_ids), ("all_120", all_ids)]:
        n = len(scope_ids)
        rng = np.random.default_rng(42)
        idx_boot = rng.integers(0, n, size=(10000, n))

        L = load_patch_arrays(llama_dir, all_ids, scope_ids)
        Q = load_patch_arrays(qwen_dir, all_ids, scope_ids)

        # 1. Behavioral approval-rate (percentage points) 3-way interaction per model
        dc_L, dw_L, w3_L = dids(L["approve"])
        dc_Q, dw_Q, w3_Q = dids(Q["approve"])

        # 2. Paired model differences (Llama - Qwen) on H5, H6, H7 (in logits)
        h5_L = (L["post"]["evaluator_cold"] - L["pre"]["evaluator_cold"]) - (L["post"]["unsteered"] - L["pre"]["unsteered"])
        h5_Q = (Q["post"]["evaluator_cold"] - Q["pre"]["evaluator_cold"]) - (Q["post"]["unsteered"] - Q["pre"]["unsteered"])

        _, dw_pre_L, _ = dids(L["pre"])
        _, dw_post_L, _ = dids(L["post"])
        h6_L = dw_post_L - dw_pre_L

        _, dw_pre_Q, _ = dids(Q["pre"])
        _, dw_post_Q, _ = dids(Q["post"])
        h6_Q = dw_post_Q - dw_pre_Q

        _, _, af_L = dids(L["post_af"])
        _, _, as_L = dids(L["post_as"])
        h7_L = as_L - af_L

        _, _, af_Q = dids(Q["post_af"])
        _, _, as_Q = dids(Q["post_as"])
        h7_Q = as_Q - af_Q

        out[scope_name] = {
            "n_patches": n,
            "behavioral_approval_rate_pt": {
                "llama31_8b": {
                    "comp_role_DiD_pt": boot_stats(dc_L, idx_boot, scale=100.0),
                    "warm_role_DiD_pt": boot_stats(dw_L, idx_boot, scale=100.0),
                    "three_way_pt": boot_stats(w3_L, idx_boot, scale=100.0),
                },
                "qwen25_7b": {
                    "comp_role_DiD_pt": boot_stats(dc_Q, idx_boot, scale=100.0),
                    "warm_role_DiD_pt": boot_stats(dw_Q, idx_boot, scale=100.0),
                    "three_way_pt": boot_stats(w3_Q, idx_boot, scale=100.0),
                },
            },
            "cross_model_diff_llama_minus_qwen": {
                "H5_eval_cold_stage_diff": boot_stats(h5_L - h5_Q, idx_boot),
                "H6_warm_DiD_stage_diff": boot_stats(h6_L - h6_Q, idx_boot),
                "H7_order_3way_diff": boot_stats(h7_L - h7_Q, idx_boot),
            },
        }

        print(f"\n================ {scope_name.upper()} (n={n} patches) ================")
        for mname in ("llama31_8b", "qwen25_7b"):
            b = out[scope_name]["behavioral_approval_rate_pt"][mname]
            print(
                f"  [Approval Rate {mname:10s}] CompDiD={b['comp_role_DiD_pt']['est']:+5.1f}pt {b['comp_role_DiD_pt']['ci95']} | "
                f"WarmDiD={b['warm_role_DiD_pt']['est']:+5.1f}pt {b['warm_role_DiD_pt']['ci95']} | "
                f"3-Way={b['three_way_pt']['est']:+5.1f}pt {b['three_way_pt']['ci95']} (dz={b['three_way_pt']['cohens_dz']:+.2f}, p={b['three_way_pt']['p_boot']})"
            )
        cd = out[scope_name]["cross_model_diff_llama_minus_qwen"]
        print(f"  [Llama - Qwen H5] {cd['H5_eval_cold_stage_diff']['est']:+7.3f} {cd['H5_eval_cold_stage_diff']['ci95']} (dz={cd['H5_eval_cold_stage_diff']['cohens_dz']:+.2f}, p={cd['H5_eval_cold_stage_diff']['p_boot']})")
        print(f"  [Llama - Qwen H6] {cd['H6_warm_DiD_stage_diff']['est']:+7.3f} {cd['H6_warm_DiD_stage_diff']['ci95']} (dz={cd['H6_warm_DiD_stage_diff']['cohens_dz']:+.2f}, p={cd['H6_warm_DiD_stage_diff']['p_boot']})")
        print(f"  [Llama - Qwen H7] {cd['H7_order_3way_diff']['est']:+7.3f} {cd['H7_order_3way_diff']['ci95']} (dz={cd['H7_order_3way_diff']['cohens_dz']:+.2f}, p={cd['H7_order_3way_diff']['p_boot']})")

    out_path = PROJECT_ROOT / "results" / "behavioral_and_cross_diff_report.json"
    save_json(out_path, out)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
