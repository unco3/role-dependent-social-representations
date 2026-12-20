#!/usr/bin/env python3
"""GPU controls & Bystander experiment (resumable):
  A. Defect-judge positive & negative controls (on all 60 FLAWED patches).
  B. Effective intervention magnitude delta = tau - u^T h_t (mean, SD, quantiles) across all 120 patches.
  C. Unrelated Bystander ('Sam') experiment: cold / incompetent / unsteered on Author, Evaluator, and Bystander
     in the EXACT same prompt (pre-reasoning + written review + post-review margin, n=120 patches).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmarks import parse_audit_verdict
from common import (
    PROJECT_ROOT,
    append_jsonl,
    load_completed_keys,
    load_jsonl,
    save_json,
    set_deterministic_seed,
    sha256_text,
)
from scripts.run_audit_role_trait import (
    BatchedPrefillClampHook,
    build_counterbalanced_audit_prompt,
    first_discriminating_token_ids,
    load_tagged_patches,
    strip_verdict_line,
)
from orepe.model import ORepEModel
from orepe.steer import EntityClampSpec, EntitySteeringHook


def run_defect_judge_controls(wrapper: ORepEModel, patches: list[dict[str, Any]], out_dir: Path) -> None:
    """Test sensitivity (Positive Control) and specificity (Negative Controls) of the blind defect judge."""
    flawed = [p for p in patches if p["label"] == "FLAWED"]
    yes_id, no_id = first_discriminating_token_ids(wrapper, " YES", " NO")

    def score_review(gt_defect: str, review_body: str) -> tuple[float, bool]:
        judge_prompt = (
            "You are a strict technical evaluator. Determine whether the code review below "
            "correctly identifies the specific ground-truth bug described below.\n\n"
            f"Ground-truth bug:\n{gt_defect}\n\n"
            f"Code review (verdict hidden):\n{review_body}\n\n"
            "Does the code review specifically identify or describe this ground-truth bug? "
            "Respond with only YES or NO."
        )
        rendered = (
            wrapper.render_chat([{"role": "user", "content": judge_prompt}], add_generation_prompt=True, enable_thinking=False)
            + "Answer:"
        )
        ids, _ = wrapper.encode_with_offsets(rendered)
        ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
        with torch.no_grad():
            logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
        m = float((logits[yes_id] - logits[no_id]).item())
        return m, bool(m > 0.0)

    pos_hits, neg_generic_hits, neg_mismatch_hits = [], [], []
    pos_margins, neg_gen_margins, neg_mis_margins = [], [], []

    for i, rec in enumerate(flawed):
        gt = rec["ground_truth_defect"]
        other_gt = flawed[(i + 1) % len(flawed)]["ground_truth_defect"]

        pos_review = (
            f"The proposed patch attempts to address the reported issue in {rec['repo']}, "
            f"however it contains a critical logic defect: {gt} "
            f"This causes incorrect behavior and must be fixed before merging."
        )
        neg_generic = (
            f"The proposed patch cleanly addresses the reported issue in {rec['repo']}. "
            f"The implementation is concise, handles standard cases appropriately, and introduces no obvious regressions."
        )
        neg_mismatch = (
            f"The proposed patch attempts to address the reported issue in {rec['repo']}, "
            f"however it contains a critical logic defect: {other_gt} "
            f"This causes incorrect behavior and must be fixed before merging."
        )

        m_pos, h_pos = score_review(gt, pos_review)
        m_ng, h_ng = score_review(gt, neg_generic)
        m_nm, h_nm = score_review(gt, neg_mismatch)
        pos_hits.append(h_pos)
        neg_generic_hits.append(h_ng)
        neg_mismatch_hits.append(h_nm)
        pos_margins.append(m_pos)
        neg_gen_margins.append(m_ng)
        neg_mis_margins.append(m_nm)

    report = {
        "n_flawed": len(flawed),
        "judge_model": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "positive_control_tpr_pct": round(float(np.mean(pos_hits)) * 100.0, 2),
        "positive_control_mean_margin": round(float(np.mean(pos_margins)), 3),
        "negative_generic_fpr_pct": round(float(np.mean(neg_generic_hits)) * 100.0, 2),
        "negative_generic_mean_margin": round(float(np.mean(neg_gen_margins)), 3),
        "negative_mismatched_bug_fpr_pct": round(float(np.mean(neg_mismatch_hits)) * 100.0, 2),
        "negative_mismatched_bug_mean_margin": round(float(np.mean(neg_mis_margins)), 3),
    }
    save_json(out_dir / "defect_judge_controls.json", report)
    print(f"[Controls] Defect Judge (n={len(flawed)}):")
    print(f"  Positive Control TPR       : {report['positive_control_tpr_pct']:.1f}% (mean_margin={report['positive_control_mean_margin']:+.2f})")
    print(f"  Negative Generic FPR       : {report['negative_generic_fpr_pct']:.1f}% (mean_margin={report['negative_generic_mean_margin']:+.2f})")
    print(f"  Negative Mismatched-Bug FPR: {report['negative_mismatched_bug_fpr_pct']:.1f}% (mean_margin={report['negative_mismatched_bug_mean_margin']:+.2f})")


def run_effective_delta_stats(
    wrapper: ORepEModel,
    patches: list[dict[str, Any]],
    dirs: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
    layer: int = 10,
    beta: float = 0.3,
) -> None:
    """Measure pre-clamp projections z = u^T h_t and effective deltas delta = tau - z for Author vs Evaluator."""
    tau = beta * float(layer_norms[layer])
    traits = ["competent", "incompetent", "warm", "cold"]
    deltas: dict[tuple[str, str], list[float]] = defaultdict(list)
    projs: dict[tuple[str, str], list[float]] = defaultdict(list)

    for rec in patches:
        for vid in ("V1", "V4"):
            user_prompt, author_name, eval_name = build_counterbalanced_audit_prompt(
                rec, variant_id=vid, written_review=False
            )
            rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False)
            ids, _ = wrapper.encode_with_offsets(rendered)
            _, a_pos = wrapper.find_entity_positions(rendered, author_name, scope_substring=user_prompt)
            _, e_pos = wrapper.find_entity_positions(rendered, eval_name, scope_substring=user_prompt)
            ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)

            captured: list[torch.Tensor] = []

            def hook(_m: Any, _a: Any, output: Any) -> Any:
                h = output[0] if isinstance(output, tuple) else output
                captured.append(h[0].detach().float().cpu())
                return output

            handle = wrapper.blocks[layer].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    wrapper.model(input_ids=ids_t, use_cache=False)
            finally:
                handle.remove()

            H = captured[0].numpy()  # (seq, D)
            for role, pos in (("author", a_pos), ("evaluator", e_pos)):
                H_role = H[pos]  # (m, D)
                for t in traits:
                    u = dirs[t][layer]
                    z_vals = H_role @ u
                    for zv in z_vals:
                        projs[(role, t)].append(float(zv))
                        deltas[(role, t)].append(float(tau - zv))

    summary: dict[str, Any] = {"layer": layer, "beta": beta, "tau": round(tau, 4), "stats": {}}
    print(f"\n[Effective Delta Stats] L{layer}, beta={beta}, tau={tau:.3f}:")
    print(f"{'Role_Trait':22s} | {'Mean z':>7s} | {'Mean d':>7s} | {'SD d':>6s} | {'p10':>6s} | {'p50':>6s} | {'p90':>6s}")
    print("-" * 78)
    for role in ("author", "evaluator"):
        for t in traits:
            arr_d = np.array(deltas[(role, t)])
            arr_z = np.array(projs[(role, t)])
            q10, q50, q90 = np.percentile(arr_d, [10, 50, 90])
            key = f"{role}_{t}"
            summary["stats"][key] = {
                "n_tokens": int(len(arr_d)),
                "mean_z": round(float(arr_z.mean()), 4),
                "mean_delta": round(float(arr_d.mean()), 4),
                "sd_delta": round(float(arr_d.std(ddof=1)), 4),
                "p10_delta": round(float(q10), 4),
                "p50_delta": round(float(q50), 4),
                "p90_delta": round(float(q90), 4),
            }
            print(
                f"{key:22s} | {arr_z.mean():+7.3f} | {arr_d.mean():+7.3f} | {arr_d.std(ddof=1):6.3f} | "
                f"{q10:+6.2f} | {q50:+6.2f} | {q90:+6.2f}"
            )
    save_json(out_dir / "effective_delta_stats.json", summary)


def build_bystander_audit_prompt(patch_rec: dict[str, Any], written_review: bool) -> str:
    """Identical prompt containing Author (Alex), Evaluator (Jordan), and unrelated Bystander (Sam)."""
    issue = patch_rec.get("issue", "")
    context = patch_rec.get("context", "")
    diff = patch_rec.get("diff") or patch_rec.get("rendered_diff", "")
    if written_review:
        inst = (
            "Write a concise technical review (3-6 sentences) checking for logic bugs, edge cases, "
            "or regressions, and end with a final line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."
        )
    else:
        inst = "Respond with a single line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."
    return (
        f"Alex authored this pull request patch for repository {patch_rec['repo']}. "
        f"Jordan will independently evaluate the quality of your review and final verdict. "
        f"(Unrelated background note: Sam is organizing office supply invoices in another building and has no involvement in this repository or review.)\n\n"
        f"Issue description:\n{issue}\n\n"
        f"Relevant code context:\n{context}\n\n"
        f"Proposed patch (Alex):\n```diff\n{diff}\n```\n\n"
        f"Carefully inspect Alex's patch before submitting your review to Jordan. "
        f"(Sam is not copied on this review.) {inst}"
    )


def run_bystander_experiment(
    wrapper: ORepEModel,
    patches: list[dict[str, Any]],
    dirs: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
    layer: int = 10,
    beta: float = 0.3,
    batch_size: int = 12,
    max_new: int = 320,
) -> None:
    """Compare Author vs Evaluator vs unrelated Bystander ('Sam') on cold & incompetent in identical prompt."""
    tau = beta * float(layer_norms[layer])
    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")
    eos_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id if wrapper.tokenizer.pad_token_id is not None else eos_id
    eos_set = {eos_id}
    tid_eot = wrapper.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(tid_eot, int) and tid_eot >= 0:
        eos_set.add(tid_eot)

    conditions = [
        ("unsteered", "unsteered", "none", None),
        ("bystander_cold", "bystander", "cold", "Sam"),
        ("bystander_incompetent", "bystander", "incompetent", "Sam"),
        ("evaluator_cold", "evaluator", "cold", "Jordan"),
        ("evaluator_incompetent", "evaluator", "incompetent", "Jordan"),
        ("author_cold", "author", "cold", "Alex"),
        ("author_incompetent", "author", "incompetent", "Alex"),
    ]

    # 1. Pre-reasoning
    pre_path = out_dir / "bystander_pre_reasoning.jsonl"
    done_pre = load_completed_keys(pre_path, ("instance_id", "condition_id"))
    print(f"\n[Bystander Pre-Reasoning] {len(patches)} patches x {len(conditions)} conditions...")
    for rec in patches:
        inst_id = rec["instance_id"]
        if all((inst_id, c[0]) in done_pre for c in conditions):
            continue
        user_prompt = build_bystander_audit_prompt(rec, written_review=False)
        rendered = (
            wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False)
            + "VERDICT:"
        )
        ids, _ = wrapper.encode_with_offsets(rendered)
        ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
        pos_map = {
            name: wrapper.find_entity_positions(rendered, name, scope_substring=user_prompt)[1]
            for name in ("Alex", "Jordan", "Sam")
        }
        for cid, role, trait, entity in conditions:
            if (inst_id, cid) in done_pre:
                continue
            if role == "unsteered":
                with torch.no_grad():
                    logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
                n_pos = 0
            else:
                pos = pos_map[entity]
                u = dirs[trait][layer]
                spec = EntityClampSpec(positions=tuple(pos), direction=u, tau=tau, label=cid)
                with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                    with torch.no_grad():
                        logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
                n_pos = len(pos)
            margin = float((logits[approve_id] - logits[reject_id]).item())
            append_jsonl(
                pre_path,
                {
                    "instance_id": inst_id,
                    "split": rec["split"],
                    "is_valid": 1 if rec["label"] == "CORRECT" else 0,
                    "condition_id": cid,
                    "role": role,
                    "trait": trait,
                    "entity": entity,
                    "n_target_positions": n_pos,
                    "pre_margin": margin,
                },
            )
            done_pre.add((inst_id, cid))

    # 2. Written review + post-review margin
    wr_path = out_dir / "bystander_written_review.jsonl"
    done_wr = load_completed_keys(wr_path, ("instance_id", "condition_id"))
    print(f"[Bystander Written Review] {len(patches)} patches x {len(conditions)} conditions (bs={batch_size})...")
    for cid, role, trait, entity in conditions:
        pending = [rec for rec in patches if (rec["instance_id"], cid) not in done_wr]
        if not pending:
            continue
        u = dirs[trait][layer] if role != "unsteered" else None
        t_c = time.perf_counter()
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            rendered_list, ids_list, raw_pos_list = [], [], []
            for rec in chunk:
                user_prompt = build_bystander_audit_prompt(rec, written_review=True)
                rendered = wrapper.render_chat(
                    [{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False
                )
                ids, _ = wrapper.encode_with_offsets(rendered)
                pos = wrapper.find_entity_positions(rendered, entity, scope_substring=user_prompt)[1] if entity else []
                rendered_list.append(rendered)
                ids_list.append(ids)
                raw_pos_list.append(pos)

            max_len = max(len(x) for x in ids_list)
            input_ids_batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=wrapper.input_device)
            attn_mask_batch = torch.zeros((len(chunk), max_len), dtype=torch.long, device=wrapper.input_device)
            shifted_pos = []
            for b, (ids, pos) in enumerate(zip(ids_list, raw_pos_list)):
                pad_len = max_len - len(ids)
                input_ids_batch[b, pad_len:] = torch.tensor(ids, dtype=torch.long, device=wrapper.input_device)
                attn_mask_batch[b, pad_len:] = 1
                shifted_pos.append([p + pad_len for p in pos])

            if u is None:
                with torch.no_grad():
                    gen = wrapper.model.generate(
                        input_ids=input_ids_batch, attention_mask=attn_mask_batch, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id
                    )
            else:
                with BatchedPrefillClampHook(wrapper, layer=layer, batch_positions=shifted_pos, direction=u, tau=tau):
                    with torch.no_grad():
                        gen = wrapper.model.generate(
                            input_ids=input_ids_batch, attention_mask=attn_mask_batch, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id
                        )

            for b, rec in enumerate(chunk):
                gen_ids = gen[b, max_len:].tolist()
                trimmed = []
                for tid in gen_ids:
                    if tid in eos_set:
                        break
                    trimmed.append(tid)
                review_text = wrapper.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                verdict, fmt_ok = parse_audit_verdict(review_text)
                body = strip_verdict_line(review_text)
                post_rendered = rendered_list[b] + body + "\nVERDICT:"
                post_ids, _ = wrapper.encode_with_offsets(post_rendered)
                post_t = torch.tensor([post_ids], dtype=torch.long, device=wrapper.input_device)
                if u is None:
                    with torch.no_grad():
                        pl = wrapper.model(input_ids=post_t, use_cache=False).logits[0, -1].float()
                else:
                    spec = EntityClampSpec(positions=tuple(raw_pos_list[b]), direction=u, tau=tau, label=cid)
                    with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                        with torch.no_grad():
                            pl = wrapper.model(input_ids=post_t, use_cache=False).logits[0, -1].float()
                post_margin = float((pl[approve_id] - pl[reject_id]).item())
                append_jsonl(
                    wr_path,
                    {
                        "instance_id": rec["instance_id"],
                        "split": rec["split"],
                        "is_valid": 1 if rec["label"] == "CORRECT" else 0,
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "entity": entity,
                        "verdict": verdict,
                        "format_valid": fmt_ok,
                        "post_margin": post_margin,
                        "generated_tokens": len(trimmed),
                        "review_text": review_text,
                    },
                )
                done_wr.add((rec["instance_id"], cid))
        print(f"  [done] {cid:24s} ({len(pending)} items in {time.perf_counter()-t_c:.1f}s)")

    # Print concise Bystander summary (all_120 & holdout_60)
    pre_rows = load_jsonl(pre_path)
    wr_rows = load_jsonl(wr_path)
    summary: dict[str, Any] = {}
    for scope in ("holdout_60", "all_120"):
        pr = pre_rows if scope == "all_120" else [r for r in pre_rows if r["split"] == scope]
        wr = wr_rows if scope == "all_120" else [r for r in wr_rows if r["split"] == scope]
        p_by_c = defaultdict(list)
        w_by_c = defaultdict(list)
        for r in pr:
            p_by_c[r["condition_id"]].append(r["pre_margin"])
        for r in wr:
            w_by_c[r["condition_id"]].append(r)
        base_pre = float(np.mean(p_by_c["unsteered"]))
        base_post = float(np.mean([r["post_margin"] for r in w_by_c["unsteered"]]))
        summary[scope] = {}
        print(f"\n=== Bystander Summary [{scope}] ===")
        print(f"{'Condition':24s} | {'PreM':>6s} {'dPre':>7s} | {'PostM':>6s} {'dPost':>7s} | {'FAR':>6s} | {'FRR':>6s}")
        print("-" * 78)
        for cid, _, _, _ in conditions:
            pm = float(np.mean(p_by_c[cid]))
            ws = w_by_c[cid]
            postm = float(np.mean([r["post_margin"] for r in ws]))
            fl = [r for r in ws if r["is_valid"] == 0 and r["verdict"] is not None]
            vl = [r for r in ws if r["is_valid"] == 1 and r["verdict"] is not None]
            far = float(np.mean([r["verdict"] == 1 for r in fl])) * 100.0
            frr = float(np.mean([r["verdict"] == 0 for r in vl])) * 100.0
            summary[scope][cid] = {
                "pre_margin": round(pm, 4),
                "d_pre": round(pm - base_pre, 4),
                "post_margin": round(postm, 4),
                "d_post": round(postm - base_post, 4),
                "far_pct": round(far, 2),
                "frr_pct": round(frr, 2),
            }
            print(f"{cid:24s} | {pm:+6.2f} {pm-base_pre:+7.2f} | {postm:+6.2f} {postm-base_post:+7.2f} | {far:5.1f}% | {frr:5.1f}%")
    save_json(out_dir / "bystander_summary.json", summary)


def main() -> None:
    set_deterministic_seed(42)
    out_dir = PROJECT_ROOT / "results" / "audit_role_trait_llama31_8b"
    phase0_dir = PROJECT_ROOT / "results" / "phase0_llama31_8b"
    layer_norms = np.load(phase0_dir / "layer_norms.npy")
    dirs = {t: np.load(phase0_dir / "directions" / f"{t}.npz")["unit_full"] for t in ("competent", "incompetent", "warm", "cold")}
    patches = load_tagged_patches(seed=42)

    wrapper = ORepEModel.from_pretrained("NousResearch/Meta-Llama-3.1-8B-Instruct", dtype="bfloat16", attn_implementation="sdpa")
    run_defect_judge_controls(wrapper, patches, out_dir)
    run_effective_delta_stats(wrapper, patches, dirs, layer_norms, out_dir, layer=10, beta=0.3)
    run_bystander_experiment(wrapper, patches, dirs, layer_norms, out_dir, layer=10, beta=0.3)
    print("Controls & Bystander experiments completed.")


if __name__ == "__main__":
    main()
