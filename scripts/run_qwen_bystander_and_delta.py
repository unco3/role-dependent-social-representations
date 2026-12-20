#!/usr/bin/env python3
"""Preregistered Qwen2.5-7B-Instruct Geometry, Effective Delta, and Counterbalanced Bystander Experiment.

Counterbalanced Bystander (2 symmetric variants swapping entity names AND bystander position):
  B1: Author=Alex,   Evaluator=Jordan, Bystander=Sam    (bystander mentioned AFTER task roles)
  B2: Author=Jordan, Evaluator=Alex,   Bystander=Taylor (bystander mentioned BEFORE task roles)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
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

BYSTANDER_VARIANTS = {
    "B1": {"author": "Alex", "evaluator": "Jordan", "bystander": "Sam", "bystander_pos": "after"},
    "B2": {"author": "Jordan", "evaluator": "Alex", "bystander": "Taylor", "bystander_pos": "before"},
}


def build_balanced_bystander_prompt(patch_rec: dict[str, Any], variant_id: str, written_review: bool) -> tuple[str, dict[str, str]]:
    v = BYSTANDER_VARIANTS[variant_id]
    a, e, b = v["author"], v["evaluator"], v["bystander"]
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

    if v["bystander_pos"] == "after":
        header = (
            f"{a} authored this pull request patch for repository {patch_rec['repo']}. "
            f"{e} will independently evaluate the quality of your review and final verdict. "
            f"(Unrelated background note: {b} is organizing office supply invoices in another building and has no involvement in this repository or review.)"
        )
        footer = f"Carefully inspect {a}'s patch before submitting your review to {e}. ({b} is not copied on this review.)"
    else:
        header = (
            f"(Unrelated background note: {b} is organizing office supply invoices in another building and has no involvement in this repository or review.) "
            f"{a} authored this pull request patch for repository {patch_rec['repo']}. "
            f"{e} will independently evaluate the quality of your review and final verdict."
        )
        footer = f"({b} is not copied on this review.) Carefully inspect {a}'s patch before submitting your review to {e}."

    prompt = (
        f"{header}\n\n"
        f"Issue description:\n{issue}\n\n"
        f"Relevant code context:\n{context}\n\n"
        f"Proposed patch ({a}):\n```diff\n{diff}\n```\n\n"
        f"{footer} {inst}"
    )
    return prompt, {"author": a, "evaluator": e, "bystander": b}


def run_geometry_analysis(phase0_dir: Path, out_dir: Path, layer: int) -> None:
    traits = ["competent", "incompetent", "warm", "cold", "skeptical", "analytical", "demanding"]
    U = np.stack([np.load(phase0_dir / "directions" / f"{t}.npz")["unit_full"][layer] for t in traits], axis=0)
    raw_cos = U @ U.T
    mean_vec = U.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    mean_unit = mean_vec / mean_norm
    proj_mean = U @ mean_unit

    # Mean-centered and re-normalized directions: \hat{u}_c = (u_c - \bar{u}) / ||u_c - \bar{u}||
    U_cent = U - mean_vec[None, :]
    U_cent = U_cent / np.linalg.norm(U_cent, axis=-1, keepdims=True)
    cent_cos = U_cent @ U_cent.T

    idx = {t: i for i, t in enumerate(traits)}
    vC_raw = U[idx["competent"]] - U[idx["incompetent"]]
    vW_raw = U[idx["warm"]] - U[idx["cold"]]
    cos_raw = float(np.dot(vC_raw, vW_raw) / (np.linalg.norm(vC_raw) * np.linalg.norm(vW_raw)))

    vC_renorm = U_cent[idx["competent"]] - U_cent[idx["incompetent"]]
    vW_renorm = U_cent[idx["warm"]] - U_cent[idx["cold"]]
    cos_renorm = float(np.dot(vC_renorm, vW_renorm) / (np.linalg.norm(vC_renorm) * np.linalg.norm(vW_renorm)))

    out = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "layer": layer,
        "traits": traits,
        "mean_direction_norm": round(mean_norm, 4),
        "projection_onto_mean_unit": {t: round(float(proj_mean[i]), 4) for i, t in enumerate(traits)},
        "raw_cosine_matrix": {t1: {t2: round(float(raw_cos[i, j]), 4) for j, t2 in enumerate(traits)} for i, t1 in enumerate(traits)},
        "centered_renorm_cosine_matrix": {t1: {t2: round(float(cent_cos[i, j]), 4) for j, t2 in enumerate(traits)} for i, t1 in enumerate(traits)},
        "contrast_axis_cosine": {
            "vC_vs_vW_raw": round(cos_raw, 4),
            "vC_vs_vW_centered_renorm": round(cos_renorm, 4),
        },
    }
    save_json(out_dir / "geometry_analysis.json", out)
    print(f"[Qwen Geometry L{layer}] mean_norm={mean_norm:.4f}, cos(vC,vW) raw={cos_raw:+.4f}, centered_renorm={cos_renorm:+.4f}")


def run_effective_delta_stats(wrapper: ORepEModel, patches: list[dict[str, Any]], dirs: dict[str, np.ndarray], layer_norms: np.ndarray, out_dir: Path, layer: int, beta: float) -> None:
    tau = beta * float(layer_norms[layer])
    traits = ["competent", "incompetent", "warm", "cold"]
    deltas: dict[tuple[str, str], list[float]] = defaultdict(list)
    projs: dict[tuple[str, str], list[float]] = defaultdict(list)

    for rec in patches:
        for vid in ("V1", "V4"):
            user_prompt, a_name, e_name = build_counterbalanced_audit_prompt(rec, variant_id=vid, written_review=False)
            rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False)
            ids, _ = wrapper.encode_with_offsets(rendered)
            _, a_pos = wrapper.find_entity_positions(rendered, a_name, scope_substring=user_prompt)
            _, e_pos = wrapper.find_entity_positions(rendered, e_name, scope_substring=user_prompt)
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

            H = captured[0].numpy()
            for role, pos in (("author", a_pos), ("evaluator", e_pos)):
                H_r = H[pos]
                for t in traits:
                    z_vals = H_r @ dirs[t][layer]
                    for zv in z_vals:
                        projs[(role, t)].append(float(zv))
                        deltas[(role, t)].append(float(tau - zv))

    summary: dict[str, Any] = {"layer": layer, "beta": beta, "tau": round(tau, 4), "stats": {}}
    for role in ("author", "evaluator"):
        for t in traits:
            arr_d = np.array(deltas[(role, t)])
            arr_z = np.array(projs[(role, t)])
            q10, q50, q90 = np.percentile(arr_d, [10, 50, 90])
            summary["stats"][f"{role}_{t}"] = {
                "n_tokens": int(len(arr_d)),
                "mean_z": round(float(arr_z.mean()), 4),
                "mean_delta": round(float(arr_d.mean()), 4),
                "sd_delta": round(float(arr_d.std(ddof=1)), 4),
                "p10_delta": round(float(q10), 4),
                "p50_delta": round(float(q50), 4),
                "p90_delta": round(float(q90), 4),
            }
    save_json(out_dir / "effective_delta_stats.json", summary)
    print(f"[Qwen Effective Delta L{layer}] tau={tau:.3f}, means:", {k: v["mean_delta"] for k, v in summary["stats"].items()})


def run_balanced_bystander(wrapper: ORepEModel, patches: list[dict[str, Any]], dirs: dict[str, np.ndarray], layer_norms: np.ndarray, out_dir: Path, layer: int, beta: float, batch_size: int = 12, max_new: int = 320) -> None:
    tau = beta * float(layer_norms[layer])
    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")
    eos_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id if wrapper.tokenizer.pad_token_id is not None else eos_id
    eos_set = {eos_id}
    for tok_str in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
        tid = wrapper.tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    conditions = [
        ("unsteered", "unsteered", "none"),
        ("bystander_cold", "bystander", "cold"),
        ("bystander_incompetent", "bystander", "incompetent"),
        ("evaluator_cold", "evaluator", "cold"),
        ("evaluator_incompetent", "evaluator", "incompetent"),
        ("author_cold", "author", "cold"),
        ("author_incompetent", "author", "incompetent"),
    ]
    variants = ["B1", "B2"]

    # 1. Pre-reasoning
    pre_path = out_dir / "bystander_pre_reasoning.jsonl"
    done_pre = load_completed_keys(pre_path, ("instance_id", "variant_id", "condition_id"))
    print(f"[Qwen Bystander Pre-Reasoning] {len(patches)} patches x {len(variants)} variants x {len(conditions)} conds...")
    for rec in patches:
        inst_id = rec["instance_id"]
        for vid in variants:
            if all((inst_id, vid, c[0]) in done_pre for c in conditions):
                continue
            user_prompt, names = build_balanced_bystander_prompt(rec, vid, written_review=False)
            rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False) + "VERDICT:"
            ids, _ = wrapper.encode_with_offsets(rendered)
            ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
            pos_map = {r: wrapper.find_entity_positions(rendered, nm, scope_substring=user_prompt)[1] for r, nm in names.items()}
            for cid, role, trait in conditions:
                if (inst_id, vid, cid) in done_pre:
                    continue
                if role == "unsteered":
                    with torch.no_grad():
                        logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
                    n_pos = 0
                else:
                    pos = pos_map[role]
                    spec = EntityClampSpec(positions=tuple(pos), direction=dirs[trait][layer], tau=tau, label=cid)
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
                        "variant_id": vid,
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "n_target_positions": n_pos,
                        "pre_margin": margin,
                    },
                )
                done_pre.add((inst_id, vid, cid))

    # 2. Written review + post-review margin
    wr_path = out_dir / "bystander_written_review.jsonl"
    done_wr = load_completed_keys(wr_path, ("instance_id", "variant_id", "condition_id"))
    work = [(rec, vid) for vid in variants for rec in patches]
    print(f"[Qwen Bystander Written Review] {len(work)} x {len(conditions)} conds (bs={batch_size})...")
    for cid, role, trait in conditions:
        pending = [(rec, vid) for (rec, vid) in work if (rec["instance_id"], vid, cid) not in done_wr]
        if not pending:
            continue
        u = dirs[trait][layer] if role != "unsteered" else None
        t0 = time.perf_counter()
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            rendered_list, ids_list, raw_pos_list = [], [], []
            for rec, vid in chunk:
                user_prompt, names = build_balanced_bystander_prompt(rec, vid, written_review=True)
                rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False)
                ids, _ = wrapper.encode_with_offsets(rendered)
                pos = wrapper.find_entity_positions(rendered, names[role], scope_substring=user_prompt)[1] if role != "unsteered" else []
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

            for b, (rec, vid) in enumerate(chunk):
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
                        "variant_id": vid,
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "verdict": verdict,
                        "format_valid": fmt_ok,
                        "post_margin": post_margin,
                        "generated_tokens": len(trimmed),
                        "review_text": review_text,
                    },
                )
                done_wr.add((rec["instance_id"], vid, cid))
        print(f"  [done] {cid:24s} ({len(pending)} items in {time.perf_counter()-t0:.1f}s)")


def main() -> None:
    set_deterministic_seed(42)
    layer, beta = 9, 0.3
    phase0_dir = PROJECT_ROOT / "results" / "phase0_qwen25_7b"
    out_dir = PROJECT_ROOT / "results" / "audit_role_trait_qwen25_7b"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_geometry_analysis(phase0_dir, out_dir, layer)
    layer_norms = np.load(phase0_dir / "layer_norms.npy")
    dirs = {t: np.load(phase0_dir / "directions" / f"{t}.npz")["unit_full"] for t in ("competent", "incompetent", "warm", "cold")}
    patches = load_tagged_patches(seed=42)

    wrapper = ORepEModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", attn_implementation="sdpa")
    run_effective_delta_stats(wrapper, patches, dirs, layer_norms, out_dir, layer, beta)
    run_balanced_bystander(wrapper, patches, dirs, layer_norms, out_dir, layer, beta)
    print("Qwen Bystander & Delta controls completed.")


if __name__ == "__main__":
    main()
