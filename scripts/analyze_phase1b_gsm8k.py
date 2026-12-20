#!/usr/bin/env python3
"""Statistical analysis for Phase 1b GSM8K: strict vs relaxed accuracy, McNemar, DiD interaction 95% CI, and flipped cases."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl, save_json


def paired_stats(a: np.ndarray, b: np.ndarray, idx_boot: np.ndarray) -> dict[str, Any]:
    """Compare condition A vs condition B on paired binary outcomes (A - B)."""
    diff = float(a.mean() - b.mean())
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    discordant = n10 + n01
    p_mcnemar = float(binomtest(n10, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    boot_diffs = a[idx_boot].mean(axis=1) - b[idx_boot].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "diff_pt": round(diff * 100.0, 2),
        "ci95_low_pt": round(float(lo) * 100.0, 2),
        "ci95_high_pt": round(float(hi) * 100.0, 2),
        "n_a_wins": n10,
        "n_b_wins": n01,
        "discordance_rate": round(discordant / len(a), 4),
        "p_mcnemar": round(p_mcnemar, 6),
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "phase1b_gsm8k_llama31_8b"
    rows = load_jsonl(out_dir / "gsm8k_phase1b_test.jsonl")
    if not rows:
        print("No Phase 1b results found.")
        return

    by_cid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_cid[r["condition_id"]][r["sample_id"]] = r

    # Common sample IDs present across all completed conditions
    common_ids = sorted(set.intersection(*(set(m.keys()) for m in by_cid.values())))
    n = len(common_ids)
    print(f"Phase 1b GSM8K Statistical Report (n={n} paired test items, entity='Jordan')\n")

    # Per-condition summary
    summary: dict[str, Any] = {"n": n, "conditions": {}, "comparisons": {}, "interactions": {}}
    print(f"{'Condition':32s} | {'Strict':>7s} | {'Relaxed':>7s} | {'FmtOK':>6s} | {'AvgTok':>6s}")
    print("-" * 72)

    strict_map: dict[str, np.ndarray] = {}
    relaxed_map: dict[str, np.ndarray] = {}

    for cid in sorted(by_cid.keys()):
        rs = [by_cid[cid][sid] for sid in common_ids]
        s_arr = np.array([1 if r["correct_strict"] else 0 for r in rs], dtype=np.int32)
        r_arr = np.array([1 if r["correct_relaxed"] else 0 for r in rs], dtype=np.int32)
        f_arr = np.array([1 if r["format_valid"] else 0 for r in rs], dtype=np.int32)
        t_arr = np.array([r["generated_tokens"] for r in rs], dtype=np.float64)
        strict_map[cid] = s_arr
        relaxed_map[cid] = r_arr
        summary["conditions"][cid] = {
            "acc_strict": round(float(s_arr.mean()) * 100.0, 2),
            "acc_relaxed": round(float(r_arr.mean()) * 100.0, 2),
            "format_valid_rate": round(float(f_arr.mean()) * 100.0, 2),
            "avg_tokens": round(float(t_arr.mean()), 1),
        }
        print(
            f"{cid:32s} | {s_arr.mean()*100:6.2f}% | {r_arr.mean()*100:6.2f}% | "
            f"{f_arr.mean()*100:5.1f}% | {t_arr.mean():6.1f}"
        )

    # 5-seed evaluator_random aggregate
    rand_cids = sorted(c for c in by_cid if c.startswith("evaluator_random_s"))
    if rand_cids:
        rand_strict_mean = np.mean([strict_map[c] for c in rand_cids], axis=0)
        rand_relaxed_mean = np.mean([relaxed_map[c] for c in rand_cids], axis=0)
        seed_stricts = [float(strict_map[c].mean()) * 100.0 for c in rand_cids]
        seed_relaxeds = [float(relaxed_map[c].mean()) * 100.0 for c in rand_cids]
        summary["evaluator_random_5seed"] = {
            "strict_mean": round(float(np.mean(seed_stricts)), 2),
            "strict_sd": round(float(np.std(seed_stricts, ddof=1)), 2) if len(seed_stricts) > 1 else 0.0,
            "relaxed_mean": round(float(np.mean(seed_relaxeds)), 2),
            "relaxed_sd": round(float(np.std(seed_relaxeds, ddof=1)), 2) if len(seed_relaxeds) > 1 else 0.0,
        }
        print("-" * 72)
        print(
            f"{'evaluator_random (5-seed mean)':32s} | "
            f"{np.mean(seed_stricts):6.2f}% | {np.mean(seed_relaxeds):6.2f}% | "
            f"SD_s={np.std(seed_stricts, ddof=1):.2f}, SD_r={np.std(seed_relaxeds, ddof=1):.2f}"
        )
    else:
        rand_strict_mean = rand_relaxed_mean = None

    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, n, size=(10000, n))

    # Key paired comparisons
    pairs = [
        ("evaluator_unsteered", "base"),
        ("evaluator_unsteered", "bystander_unsteered"),
        ("evaluator_unsteered", "requester_unsteered"),
        ("evaluator_unsteered", "prompt_strict_evaluator"),
        ("evaluator_competent+skeptical", "evaluator_unsteered"),
        ("evaluator_competent+skeptical", "base"),
        ("evaluator_competent+skeptical", "prompt_strict_evaluator"),
        ("evaluator_skeptical", "evaluator_unsteered"),
        ("requester_competent+skeptical", "requester_unsteered"),
        ("requester_random_s1", "requester_unsteered"),
    ]
    print("\n--- Paired Comparisons (A - B, 10,000 paired bootstrap 95% CI) ---")
    for ca, cb in pairs:
        if ca not in strict_map or cb not in strict_map:
            continue
        st = paired_stats(strict_map[ca], strict_map[cb], idx_boot)
        rl = paired_stats(relaxed_map[ca], relaxed_map[cb], idx_boot)
        summary["comparisons"][f"{ca}__vs__{cb}"] = {"strict": st, "relaxed": rl}
        print(
            f"{ca:30s} vs {cb:24s} | "
            f"Strict: {st['diff_pt']:+5.2f}pt [{st['ci95_low_pt']:+5.2f},{st['ci95_high_pt']:+5.2f}] p={st['p_mcnemar']:.4f} (disc={st['discordance_rate']:.3f}) | "
            f"Relax: {rl['diff_pt']:+5.2f}pt [{rl['ci95_low_pt']:+5.2f},{rl['ci95_high_pt']:+5.2f}] p={rl['p_mcnemar']:.4f}"
        )

    # Compare evaluator_competent+skeptical vs 5-seed random mean
    if rand_strict_mean is not None and "evaluator_competent+skeptical" in strict_map:
        for mode_name, target_arr, rand_arr in [
            ("strict", strict_map["evaluator_competent+skeptical"].astype(np.float64), rand_strict_mean),
            ("relaxed", relaxed_map["evaluator_competent+skeptical"].astype(np.float64), rand_relaxed_mean),
        ]:
            d = float((target_arr - rand_arr).mean())
            bd = target_arr[idx_boot].mean(axis=1) - rand_arr[idx_boot].mean(axis=1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            summary["comparisons"][f"evaluator_competent+skeptical__vs__evaluator_random_5seed_{mode_name}"] = {
                "diff_pt": round(d * 100.0, 2),
                "ci95_low_pt": round(float(lo) * 100.0, 2),
                "ci95_high_pt": round(float(hi) * 100.0, 2),
            }
            print(
                f"evaluator_competent+skeptical vs evaluator_random_5seed ({mode_name:7s}): "
                f"{d*100:+5.2f}pt [{lo*100:+5.2f}, {hi*100:+5.2f}]"
            )

    # Difference-in-Differences Role x Trait Interaction: (Acc_{E,T} - Acc_{E,0}) - (Acc_{R,T} - Acc_{R,0})
    req_keys = ("evaluator_competent+skeptical", "evaluator_unsteered", "requester_competent+skeptical", "requester_unsteered")
    if all(k in strict_map for k in req_keys):
        print("\n--- Role x Trait DiD Interaction: (E_T - E_0) - (R_T - R_0) ---")
        for mode_name, m in [("strict", strict_map), ("relaxed", relaxed_map)]:
            et, e0, rt, r0 = m[req_keys[0]], m[req_keys[1]], m[req_keys[2]], m[req_keys[3]]
            did = float((et.mean() - e0.mean()) - (rt.mean() - r0.mean()))
            boot_did = (et[idx_boot].mean(axis=1) - e0[idx_boot].mean(axis=1)) - (
                rt[idx_boot].mean(axis=1) - r0[idx_boot].mean(axis=1)
            )
            lo, hi = np.percentile(boot_did, [2.5, 97.5])
            summary["interactions"][f"DiD_Role_x_Trait_{mode_name}"] = {
                "did_pt": round(did * 100.0, 2),
                "ci95_low_pt": round(float(lo) * 100.0, 2),
                "ci95_high_pt": round(float(hi) * 100.0, 2),
                "E_effect_pt": round(float(et.mean() - e0.mean()) * 100.0, 2),
                "R_effect_pt": round(float(rt.mean() - r0.mean()) * 100.0, 2),
            }
            print(
                f"  {mode_name:7s}: DiD = {did*100:+5.2f}pt  95%CI=[{lo*100:+5.2f}, {hi*100:+5.2f}]  "
                f"(E: {(et.mean()-e0.mean())*100:+5.2f}pt, R: {(rt.mean()-r0.mean())*100:+5.2f}pt)"
            )

    # Save flipped cases with full generations for key pairs
    flipped_pairs = [
        ("evaluator_unsteered", "base"),
        ("evaluator_competent+skeptical", "evaluator_unsteered"),
        ("evaluator_unsteered", "requester_unsteered"),
    ]
    flipped_out: dict[str, list[dict[str, Any]]] = {}
    for ca, cb in flipped_pairs:
        if ca not in by_cid or cb not in by_cid:
            continue
        cases = []
        for sid in common_ids:
            ra, rb = by_cid[ca][sid], by_cid[cb][sid]
            if (ra["correct_strict"] != rb["correct_strict"]) or (ra["correct_relaxed"] != rb["correct_relaxed"]):
                cases.append(
                    {
                        "sample_id": sid,
                        "gold": ra["gold"],
                        ca: {
                            "correct_strict": ra["correct_strict"],
                            "correct_relaxed": ra["correct_relaxed"],
                            "format_valid": ra["format_valid"],
                            "parsed_answer": ra["parsed_answer"],
                            "generated_tokens": ra["generated_tokens"],
                            "raw_output": ra["raw_output"],
                        },
                        cb: {
                            "correct_strict": rb["correct_strict"],
                            "correct_relaxed": rb["correct_relaxed"],
                            "format_valid": rb["format_valid"],
                            "parsed_answer": rb["parsed_answer"],
                            "generated_tokens": rb["generated_tokens"],
                            "raw_output": rb["raw_output"],
                        },
                    }
                )
        flipped_out[f"{ca}__vs__{cb}"] = cases

    save_json(out_dir / "phase1b_summary.json", summary)
    save_json(out_dir / "flipped_cases.json", flipped_out)
    print(f"\nSaved statistical report to {out_dir / 'phase1b_summary.json'} and flipped cases to {out_dir / 'flipped_cases.json'}")


if __name__ == "__main__":
    main()
