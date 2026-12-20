#!/usr/bin/env python3
"""Layer 1 Geometry Empirical Reference Distribution (105 disjoint trait-pair contrasts)
and 4-term cross-term decomposition for both Llama-3.1-8B (L10) and Qwen2.5-7B (L9)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, save_json

TRAITS = ["competent", "incompetent", "warm", "cold", "skeptical", "analytical", "demanding"]


def analyze_model(model_key: str, phase0_subdir: str, layer: int) -> dict:
    d_dir = PROJECT_ROOT / "results" / phase0_subdir / "directions"
    U = np.stack([np.load(d_dir / f"{t}.npz")["unit_full"][layer] for t in TRAITS], axis=0).astype(np.float64)
    idx = {t: i for i, t in enumerate(TRAITS)}

    # Mean-centered re-normalized vectors
    mean_vec = U.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    U_cent = U - mean_vec[None, :]
    U_cent = U_cent / np.linalg.norm(U_cent, axis=-1, keepdims=True)

    # Target contrast vectors: v_C = u_comp - u_incomp, v_W = u_warm - u_cold
    vC = U[idx["competent"]] - U[idx["incompetent"]]
    vW = U[idx["warm"]] - U[idx["cold"]]
    cos_raw = float(np.dot(vC, vW) / (np.linalg.norm(vC) * np.linalg.norm(vW)))

    vC_c = U_cent[idx["competent"]] - U_cent[idx["incompetent"]]
    vW_c = U_cent[idx["warm"]] - U_cent[idx["cold"]]
    cos_cent = float(np.dot(vC_c, vW_c) / (np.linalg.norm(vC_c) * np.linalg.norm(vW_c)))

    # 4-term cross-term decomposition of <v_C, v_W>
    dot_cw = float(np.dot(U[idx["competent"]], U[idx["warm"]]))
    dot_ic = float(np.dot(U[idx["incompetent"]], U[idx["cold"]]))
    dot_cc = float(np.dot(U[idx["competent"]], U[idx["cold"]]))
    dot_iw = float(np.dot(U[idx["incompetent"]], U[idx["warm"]]))
    dot_sum = dot_cw - dot_cc - dot_iw + dot_ic
    denom = float(np.linalg.norm(vC) * np.linalg.norm(vW))

    # Empirical reference distribution: all 105 unordered pairs of disjoint 2-trait contrasts
    # C(7, 2) * C(5, 2) / 2 = 21 * 10 / 2 = 105
    ref_abs_cos = []
    pair_list = list(combinations(range(len(TRAITS)), 2))
    for p_idx, (a, b) in enumerate(pair_list):
        for c, d in pair_list[p_idx + 1 :]:
            if len({a, b, c, d}) != 4:
                continue
            v1 = U[a] - U[b]
            v2 = U[c] - U[d]
            val = abs(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))
            ref_abs_cos.append(val)

    ref_arr = np.array(ref_abs_cos, dtype=np.float64)
    assert len(ref_arr) == 105, f"Expected 105 disjoint pairs, got {len(ref_arr)}"
    pct_rank = float(100.0 * np.mean(ref_arr <= abs(cos_raw)))

    return {
        "model": model_key,
        "layer": layer,
        "mean_direction_norm": round(mean_norm, 4),
        "cos_vC_vW_raw": round(cos_raw, 4),
        "cos_vC_vW_centered_renorm": round(cos_cent, 4),
        "cross_term_decomposition": {
            "comp_warm": round(dot_cw, 4),
            "incomp_cold": round(dot_ic, 4),
            "neg_comp_cold": round(-dot_cc, 4),
            "neg_incomp_warm": round(-dot_iw, 4),
            "numerator_sum": round(dot_sum, 4),
            "denominator_norm_prod": round(denom, 4),
            "reconstructed_cos": round(dot_sum / denom, 4),
        },
        "empirical_reference_105_pairs": {
            "n_pairs": int(len(ref_arr)),
            "median": round(float(np.median(ref_arr)), 4),
            "p90": round(float(np.percentile(ref_arr, 90)), 4),
            "max": round(float(np.max(ref_arr)), 4),
            "target_percentile": round(pct_rank, 1),
        },
    }


def main() -> None:
    report = {
        "llama31_8b": analyze_model("llama31_8b", "phase0_llama31_8b", layer=10),
        "qwen25_7b": analyze_model("qwen25_7b", "phase0_qwen25_7b", layer=9),
    }
    out_path = PROJECT_ROOT / "results" / "geometry_reference_summary.json"
    save_json(out_path, report)

    for key, r in report.items():
        ref = r["empirical_reference_105_pairs"]
        ct = r["cross_term_decomposition"]
        print(f"=== {key} @ L{r['layer']} ===")
        print(f"  cos(v_C, v_W): raw={r['cos_vC_vW_raw']:+.4f}, centered_renorm={r['cos_vC_vW_centered_renorm']:+.4f}")
        print(
            f"  105-pair ref : median={ref['median']:.4f}, p90={ref['p90']:.4f}, "
            f"max={ref['max']:.4f}, target_pct={ref['target_percentile']:.1f}%"
        )
        print(
            f"  cross-terms  : cw={ct['comp_warm']:+.4f}, ic={ct['incomp_cold']:+.4f}, "
            f"-cc={ct['neg_comp_cold']:+.4f}, -iw={ct['neg_incomp_warm']:+.4f}"
        )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
