#!/usr/bin/env python3
"""Layer 1 Geometry Analysis: raw & centered cosine matrices, mean-direction projections, and contrast-axis cosines."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, save_json


def main() -> None:
    layer = 10
    d_dir = PROJECT_ROOT / "results" / "phase0_llama31_8b" / "directions"
    traits = ["competent", "incompetent", "warm", "cold", "skeptical", "analytical", "demanding"]
    U = np.stack([np.load(d_dir / f"{t}.npz")["unit_full"][layer] for t in traits], axis=0)  # (7, D)

    # Raw cosine similarity matrix
    raw_cos = U @ U.T

    # Mean direction across all 7 traits
    mean_vec = U.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    mean_unit = mean_vec / mean_norm
    proj_onto_mean = U @ mean_unit

    # Mean-centered directions (subtract mean across 7 traits, then unit-normalize)
    U_cent = U - mean_vec[None, :]
    U_cent = U_cent / np.linalg.norm(U_cent, axis=-1, keepdims=True)
    cent_cos = U_cent @ U_cent.T

    # Contrast axes: v_C = u_competent - u_incompetent, v_W = u_warm - u_cold
    idx = {t: i for i, t in enumerate(traits)}
    vC_raw = U[idx["competent"]] - U[idx["incompetent"]]
    vW_raw = U[idx["warm"]] - U[idx["cold"]]
    cos_vC_vW_raw = float(np.dot(vC_raw, vW_raw) / (np.linalg.norm(vC_raw) * np.linalg.norm(vW_raw)))

    vC_cent = U_cent[idx["competent"]] - U_cent[idx["incompetent"]]
    vW_cent = U_cent[idx["warm"]] - U_cent[idx["cold"]]
    cos_vC_vW_cent = float(np.dot(vC_cent, vW_cent) / (np.linalg.norm(vC_cent) * np.linalg.norm(vW_cent)))

    out = {
        "layer": layer,
        "traits": traits,
        "mean_direction_norm": round(mean_norm, 4),
        "projection_onto_mean_unit": {t: round(float(proj_onto_mean[i]), 4) for i, t in enumerate(traits)},
        "raw_cosine_matrix": {
            t1: {t2: round(float(raw_cos[i, j]), 4) for j, t2 in enumerate(traits)} for i, t1 in enumerate(traits)
        },
        "centered_cosine_matrix": {
            t1: {t2: round(float(cent_cos[i, j]), 4) for j, t2 in enumerate(traits)} for i, t1 in enumerate(traits)
        },
        "contrast_axis_cosine": {
            "vC_vs_vW_raw": round(cos_vC_vW_raw, 4),
            "vC_vs_vW_centered": round(cos_vC_vW_cent, 4),
        },
    }

    out_path = PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b" / "geometry_analysis.json"
    save_json(out_path, out)

    print(f"=== Geometry Analysis @ Layer {layer} (Llama-3.1-8B-Instruct) ===")
    print(f"Mean direction norm (across 7 unit traits): {mean_norm:.4f}")
    print("Projections onto mean unit direction:")
    for t, p in out["projection_onto_mean_unit"].items():
        print(f"  {t:12s}: {p:+.4f}")

    print("\nCentered Cosine Similarity Matrix (after subtracting 7-trait mean):")
    hdr = f"{'':12s}" + "".join(f"{t[:8]:>9s}" for t in traits)
    print(hdr)
    print("-" * len(hdr))
    for i, t1 in enumerate(traits):
        print(f"{t1:12s}" + "".join(f"{cent_cos[i, j]:+9.3f}" for j in range(len(traits))))

    print(f"\nContrast axis cosine cos(v_C, v_W):")
    print(f"  Raw     : {cos_vC_vW_raw:+.4f}")
    print(f"  Centered: {cos_vC_vW_cent:+.4f}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
