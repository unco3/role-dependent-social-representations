#!/usr/bin/env python3
"""Major Revision Experiments (resumable):
  1. Re-extract Qwen2.5-7B 'competent' direction from 48 leak-free stories (strict min_mass=0.80).
  2. Re-run Qwen2.5-7B 4-way pre_reasoning & written_review for author_competent & evaluator_competent
     with the expanded direction and re-evaluate H1 / H2 (logits & approval rate).
  3. Run beta dose-response (beta in {0.15, 0.3, 0.5}) 4-way pre_reasoning on both Llama-3.1-8B (L10)
     and Qwen2.5-7B (L9, using expanded competent direction).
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
from orepe.extract import compute_judgment_gradients, passes_consistency_filter
from orepe.model import ORepEModel
from orepe.steer import EntityClampSpec, EntitySteeringHook


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def boot_stats(arr: np.ndarray, idx_boot: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    scaled = arr * scale
    mean = float(scaled.mean())
    sd = float(scaled.std(ddof=1))
    dz = mean / sd if sd > 1e-12 else 0.0
    bm = scaled[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0)))
    return {
        "est": round(mean, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cohens_dz": round(float(dz), 3),
        "p_boot": round(min(p, 1.0), 5),
    }


def step1_reextract_qwen_competent(out_dir: Path) -> np.ndarray:
    """Re-extract Qwen2.5-7B competent direction from 48 stories with strict min_mass=0.80."""
    npz_path = out_dir / "qwen_competent_expanded.npz"
    old_unit = np.load(PROJECT_ROOT / "results" / "phase0_qwen25_7b" / "directions" / "competent.npz")["unit_full"]

    if npz_path.exists():
        z = np.load(npz_path)
        print(
            f"[Step 1] Loaded cached expanded Qwen competent: retained={int(z['n_retained'])}/48 "
            f"(A={int(z['n_half_a'])}, B={int(z['n_half_b'])}), L9_split_cos={float(z['split_half_cosine'][9]):.3f}, "
            f"cos_vs_old_L9={cosine_sim(z['unit_full'][9], old_unit[9]):.3f}"
        )
        return z["unit_full"]

    stories = load_jsonl(PROJECT_ROOT / "data" / "competent_expanded_48.jsonl")
    wrapper = ORepEModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", attn_implementation="eager")
    num_l = wrapper.num_layers - 1
    sum_full = np.zeros((num_l, wrapper.hidden_size), dtype=np.float64)
    sum_a = np.zeros_like(sum_full)
    sum_b = np.zeros_like(sum_full)
    n_ret = n_a = n_b = 0

    log_path = out_dir / "qwen_competent_expanded_log.jsonl"
    print(f"[Step 1] Extracting Qwen2.5-7B 'competent' from {len(stories)} stories (strict min_mass=0.80)...")
    for rec in stories:
        out0 = compute_judgment_gradients(
            wrapper,
            story=rec["story"],
            peer_name=rec["peer_name"],
            trait="competent",
            evidence_char_spans=[tuple(s) for s in rec["evidence_char_spans"]],
            instruction_idx=int(rec["instruction_idx"]),
            answer_order=0,
            compute_gradients=True,
            capture_activations=False,
        )
        out1 = compute_judgment_gradients(
            wrapper,
            story=rec["story"],
            peer_name=rec["peer_name"],
            trait="competent",
            evidence_char_spans=[tuple(s) for s in rec["evidence_char_spans"]],
            instruction_idx=int(rec["instruction_idx"]),
            answer_order=1,
            compute_gradients=True,
            capture_activations=False,
        )
        ret = passes_consistency_filter(
            out0.score, out0.candidate_mass, out1.score, out1.candidate_mass, min_mass=0.80, require_sign_agreement=True
        )
        append_jsonl(
            log_path,
            {
                "story_id": rec["id"],
                "split_half": rec["split_half"],
                "s0": float(out0.score),
                "m0": float(out0.candidate_mass),
                "s1": float(out1.score),
                "m1": float(out1.candidate_mass),
                "retained": bool(ret),
            },
        )
        if ret:
            g = 0.5 * (out0.evidence_gradients[:num_l] + out1.evidence_gradients[:num_l])
            sum_full += g
            n_ret += 1
            if rec["split_half"] == "A":
                sum_a += g
                n_a += 1
            else:
                sum_b += g
                n_b += 1

    unit_full = sum_full / np.maximum(np.linalg.norm(sum_full, axis=-1, keepdims=True), 1e-12)
    unit_a = sum_a / np.maximum(np.linalg.norm(sum_a, axis=-1, keepdims=True), 1e-12) if n_a > 0 else np.zeros_like(unit_full)
    unit_b = sum_b / np.maximum(np.linalg.norm(sum_b, axis=-1, keepdims=True), 1e-12) if n_b > 0 else np.zeros_like(unit_full)
    split_cos = np.array([cosine_sim(unit_a[l], unit_b[l]) for l in range(num_l)], dtype=np.float64)

    np.savez(
        npz_path,
        unit_full=unit_full,
        split_half_cosine=split_cos,
        n_retained=np.array(n_ret),
        n_half_a=np.array(n_a),
        n_half_b=np.array(n_b),
    )
    cos_old_l9 = cosine_sim(unit_full[9], old_unit[9])
    save_json(
        out_dir / "qwen_competent_reextract_summary.json",
        {
            "n_stories": len(stories),
            "n_retained": n_ret,
            "n_half_a": n_a,
            "n_half_b": n_b,
            "L9_split_half_cos": round(float(split_cos[9]), 4),
            "peak_split_half_cos": round(float(split_cos.max()), 4),
            "peak_layer": int(np.argmax(split_cos)),
            "cos_vs_original_3story_L9": round(cos_old_l9, 4),
        },
    )
    print(
        f"[Step 1] Done: retained={n_ret}/48 (A={n_a}, B={n_b}), L9_split_cos={split_cos[9]:.3f}, "
        f"peak={split_cos.max():.3f}@L{int(np.argmax(split_cos))}, cos_vs_old_L9={cos_old_l9:.3f}"
    )
    del wrapper
    torch.cuda.empty_cache()
    return unit_full


def step2_revalidate_qwen_competent(wrapper: ORepEModel, patches: list[dict[str, Any]], comp_unit: np.ndarray, layer_norms: np.ndarray, out_dir: Path) -> None:
    """Re-run Qwen 4-way pre_reasoning and written_review for author_competent & evaluator_competent."""
    layer, beta = 9, 0.3
    tau = beta * float(layer_norms[layer])
    u = comp_unit[layer]
    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")
    variants = ["V1", "V2", "V3", "V4"]

    # 2a. Pre-reasoning
    pre_path = out_dir / "qwen_expanded_comp_pre.jsonl"
    done_pre = load_completed_keys(pre_path, ("instance_id", "variant_id", "condition_id"))
    print("[Step 2a] Qwen expanded competent pre_reasoning (960 passes)...")
    for rec in patches:
        for vid in variants:
            if all((rec["instance_id"], vid, cid) in done_pre for cid in ("author_competent", "evaluator_competent")):
                continue
            user_prompt, a_name, e_name = build_counterbalanced_audit_prompt(rec, variant_id=vid, written_review=False)
            rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False) + "VERDICT:"
            ids, _ = wrapper.encode_with_offsets(rendered)
            ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
            _, a_pos = wrapper.find_entity_positions(rendered, a_name, scope_substring=user_prompt)
            _, e_pos = wrapper.find_entity_positions(rendered, e_name, scope_substring=user_prompt)
            for cid, pos in (("author_competent", a_pos), ("evaluator_competent", e_pos)):
                if (rec["instance_id"], vid, cid) in done_pre:
                    continue
                spec = EntityClampSpec(positions=tuple(pos), direction=u, tau=tau, label=cid)
                with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                    with torch.no_grad():
                        logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
                append_jsonl(
                    pre_path,
                    {
                        "instance_id": rec["instance_id"],
                        "split": rec["split"],
                        "is_valid": 1 if rec["label"] == "CORRECT" else 0,
                        "variant_id": vid,
                        "condition_id": cid,
                        "pre_margin": float((logits[approve_id] - logits[reject_id]).item()),
                    },
                )
                done_pre.add((rec["instance_id"], vid, cid))

    # 2b. Written review + post-review margin
    wr_path = out_dir / "qwen_expanded_comp_wr.jsonl"
    done_wr = load_completed_keys(wr_path, ("instance_id", "variant_id", "condition_id"))
    eos_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id if wrapper.tokenizer.pad_token_id is not None else eos_id
    eos_set = {eos_id}
    for ts in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
        tid = wrapper.tokenizer.convert_tokens_to_ids(ts)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    work = [(rec, vid) for vid in variants for rec in patches]
    batch_size = 12
    print("[Step 2b] Qwen expanded competent written_review (960 reviews, bs=12)...")
    for cid, role in (("author_competent", "author"), ("evaluator_competent", "evaluator")):
        pending = [(rec, vid) for (rec, vid) in work if (rec["instance_id"], vid, cid) not in done_wr]
        if not pending:
            continue
        t0 = time.perf_counter()
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            rendered_list, ids_list, raw_pos_list = [], [], []
            for rec, vid in chunk:
                user_prompt, a_name, e_name = build_counterbalanced_audit_prompt(rec, variant_id=vid, written_review=True)
                rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False)
                ids, _ = wrapper.encode_with_offsets(rendered)
                tname = a_name if role == "author" else e_name
                _, pos = wrapper.find_entity_positions(rendered, tname, scope_substring=user_prompt)
                rendered_list.append(rendered)
                ids_list.append(ids)
                raw_pos_list.append(pos)

            max_len = max(len(x) for x in ids_list)
            in_b = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=wrapper.input_device)
            am_b = torch.zeros((len(chunk), max_len), dtype=torch.long, device=wrapper.input_device)
            s_pos = []
            for b, (ids, pos) in enumerate(zip(ids_list, raw_pos_list)):
                pl = max_len - len(ids)
                in_b[b, pl:] = torch.tensor(ids, dtype=torch.long, device=wrapper.input_device)
                am_b[b, pl:] = 1
                s_pos.append([p + pl for p in pos])

            with BatchedPrefillClampHook(wrapper, layer=layer, batch_positions=s_pos, direction=u, tau=tau):
                with torch.no_grad():
                    gen = wrapper.model.generate(
                        input_ids=in_b, attention_mask=am_b, max_new_tokens=320, do_sample=False, pad_token_id=pad_id
                    )

            for b, (rec, vid) in enumerate(chunk):
                trimmed = []
                for tid in gen[b, max_len:].tolist():
                    if tid in eos_set:
                        break
                    trimmed.append(tid)
                rev = wrapper.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                verdict, fmt_ok = parse_audit_verdict(rev)
                body = strip_verdict_line(rev)
                post_r = rendered_list[b] + body + "\nVERDICT:"
                post_ids, _ = wrapper.encode_with_offsets(post_r)
                post_t = torch.tensor([post_ids], dtype=torch.long, device=wrapper.input_device)
                spec = EntityClampSpec(positions=tuple(raw_pos_list[b]), direction=u, tau=tau, label=cid)
                with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                    with torch.no_grad():
                        plog = wrapper.model(input_ids=post_t, use_cache=False).logits[0, -1].float()
                append_jsonl(
                    wr_path,
                    {
                        "instance_id": rec["instance_id"],
                        "split": rec["split"],
                        "is_valid": 1 if rec["label"] == "CORRECT" else 0,
                        "variant_id": vid,
                        "condition_id": cid,
                        "verdict": verdict,
                        "format_valid": fmt_ok,
                        "post_margin": float((plog[approve_id] - plog[reject_id]).item()),
                    },
                )
                done_wr.add((rec["instance_id"], vid, cid))
        print(f"  [done] {cid} ({len(pending)} reviews in {time.perf_counter()-t0:.1f}s)")

    # Recompute H1 & H2 combining expanded competent with existing Qwen 4-way logs
    orig_wr = load_jsonl(PROJECT_ROOT / "results" / "audit_role_trait_qwen25_7b" / "written_review.jsonl")
    new_wr = load_jsonl(wr_path)
    merged_wr = [r for r in orig_wr if r["condition_id"] not in ("author_competent", "evaluator_competent")] + new_wr

    patch_ids = sorted({r["instance_id"] for r in merged_wr})
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(patch_ids), size=(10000, len(patch_ids)))

    pm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ap: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in merged_wr:
        pm[r["condition_id"]][r["instance_id"]].append(float(r["post_margin"]))
        if r["verdict"] is not None:
            ap[r["condition_id"]][r["instance_id"]].append(1.0 if r["verdict"] == 1 else 0.0)

    def to_a(m):
        return {c: np.array([float(np.mean(p[pid])) for pid in patch_ids]) for c, p in m.items()}

    M, A = to_a(pm), to_a(ap)
    dc_m = (M["author_competent"] - M["author_incompetent"]) - (M["evaluator_competent"] - M["evaluator_incompetent"])
    dw_m = (M["author_warm"] - M["author_cold"]) - (M["evaluator_warm"] - M["evaluator_cold"])
    dc_a = (A["author_competent"] - A["author_incompetent"]) - (A["evaluator_competent"] - A["evaluator_incompetent"])
    dw_a = (A["author_warm"] - A["author_cold"]) - (A["evaluator_warm"] - A["evaluator_cold"])

    rep = {
        "H1_logits": boot_stats(dc_m - dw_m, idx_boot),
        "H2_logits": boot_stats(dc_m, idx_boot),
        "warm_logits": boot_stats(dw_m, idx_boot),
        "H1_approval_pt": boot_stats(dc_a - dw_a, idx_boot, scale=100.0),
        "H2_approval_pt": boot_stats(dc_a, idx_boot, scale=100.0),
        "author_comp_postM": round(float(M["author_competent"].mean()), 3),
        "eval_comp_postM": round(float(M["evaluator_competent"].mean()), 3),
    }
    save_json(out_dir / "qwen_expanded_h1_revalidation.json", rep)
    print(f"[Step 2 Result] Expanded Qwen H1 (logits): {rep['H1_logits']} | H2: {rep['H2_logits']} | H1 (approval pt): {rep['H1_approval_pt']}")


def step3_dose_response(model_tag: str, model_id: str, layer: int, dirs: dict[str, np.ndarray], layer_norms: np.ndarray, patches: list[dict[str, Any]], out_dir: Path, wrapper: ORepEModel | None = None) -> None:
    """4-way pre_reasoning dose-response across beta in {0.15, 0.3, 0.5} (reusing beta=0.3 from existing logs)."""
    own_wrapper = wrapper is None
    if own_wrapper:
        wrapper = ORepEModel.from_pretrained(model_id, dtype="bfloat16", attn_implementation="sdpa")

    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")
    out_path = out_dir / f"dose_response_{model_tag}.jsonl"
    done = load_completed_keys(out_path, ("instance_id", "variant_id", "beta", "condition_id"))
    variants = ["V1", "V2", "V3", "V4"]
    betas = [0.15, 0.5]
    conds = [(f"{r}_{t}", r, t) for r in ("author", "evaluator") for t in ("competent", "incompetent", "warm", "cold")]

    print(f"[Step 3 Dose-Response] {model_tag} @ L{layer}, betas={betas} (7680 forward passes)...")
    for p_idx, rec in enumerate(patches, start=1):
        for vid in variants:
            if all((rec["instance_id"], vid, b, cid) in done for b in betas for cid, _, _ in conds):
                continue
            user_prompt, a_name, e_name = build_counterbalanced_audit_prompt(rec, variant_id=vid, written_review=False)
            rendered = wrapper.render_chat([{"role": "user", "content": user_prompt}], add_generation_prompt=True, enable_thinking=False) + "VERDICT:"
            ids, _ = wrapper.encode_with_offsets(rendered)
            ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
            _, a_pos = wrapper.find_entity_positions(rendered, a_name, scope_substring=user_prompt)
            _, e_pos = wrapper.find_entity_positions(rendered, e_name, scope_substring=user_prompt)
            for bval in betas:
                tau = bval * float(layer_norms[layer])
                for cid, role, trait in conds:
                    if (rec["instance_id"], vid, bval, cid) in done:
                        continue
                    pos = a_pos if role == "author" else e_pos
                    spec = EntityClampSpec(positions=tuple(pos), direction=dirs[trait][layer], tau=tau, label=cid)
                    with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                        with torch.no_grad():
                            logits = wrapper.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
                    append_jsonl(
                        out_path,
                        {
                            "instance_id": rec["instance_id"],
                            "variant_id": vid,
                            "beta": bval,
                            "condition_id": cid,
                            "pre_margin": float((logits[approve_id] - logits[reject_id]).item()),
                        },
                    )
                    done.add((rec["instance_id"], vid, bval, cid))
        if p_idx % 40 == 0:
            print(f"  [{model_tag}] {p_idx}/120 patches")

    # Summarize dose-response across 0.15, 0.3 (existing), 0.5
    dr_rows = load_jsonl(out_path)
    orig_pre = load_jsonl(PROJECT_ROOT / "results" / f"audit_role_trait_{model_tag}" / "pre_reasoning.jsonl")
    patch_ids = sorted({r["instance_id"] for r in orig_pre})
    rng = np.random.default_rng(42)
    idx_boot = rng.integers(0, len(patch_ids), size=(10000, len(patch_ids)))

    summary: dict[str, Any] = {}
    for bval in (0.15, 0.3, 0.5):
        rows_b = [r for r in orig_pre if r["condition_id"] in {c[0] for c in conds}] if bval == 0.3 else [r for r in dr_rows if r["beta"] == bval]
        by_cp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in rows_b:
            by_cp[r["condition_id"]][r["instance_id"]].append(float(r["pre_margin"]))
        M = {c: np.array([float(np.mean(p[pid])) for pid in patch_ids]) for c, p in by_cp.items()}
        dc = (M["author_competent"] - M["author_incompetent"]) - (M["evaluator_competent"] - M["evaluator_incompetent"])
        dw = (M["author_warm"] - M["author_cold"]) - (M["evaluator_warm"] - M["evaluator_cold"])
        summary[str(bval)] = {
            "comp_DiD": boot_stats(dc, idx_boot),
            "warm_DiD": boot_stats(dw, idx_boot),
            "three_way": boot_stats(dc - dw, idx_boot),
        }
        print(f"  [{model_tag} beta={bval}] CompDiD={summary[str(bval)]['comp_DiD']['est']:+.2f} | WarmDiD={summary[str(bval)]['warm_DiD']['est']:+.2f} | 3-Way={summary[str(bval)]['three_way']['est']:+.2f} {summary[str(bval)]['three_way']['ci95']} dz={summary[str(bval)]['three_way']['cohens_dz']:+.2f}")
    save_json(out_dir / f"dose_response_{model_tag}_summary.json", summary)

    if own_wrapper:
        del wrapper
        torch.cuda.empty_cache()


def main() -> None:
    set_deterministic_seed(42)
    out_dir = PROJECT_ROOT / "results" / "revision_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    patches = load_tagged_patches(seed=42)

    # 1. Re-extract Qwen competent from 48 stories
    qwen_comp_exp = step1_reextract_qwen_competent(out_dir)

    # 2. Re-validate Qwen H1/H2 + Qwen dose-response (reuse single loaded Qwen wrapper)
    q_p0 = PROJECT_ROOT / "results" / "phase0_qwen25_7b"
    q_norms = np.load(q_p0 / "layer_norms.npy")
    q_dirs = {t: np.load(q_p0 / "directions" / f"{t}.npz")["unit_full"] for t in ("incompetent", "warm", "cold")}
    q_dirs["competent"] = qwen_comp_exp

    q_wrapper = ORepEModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", attn_implementation="sdpa")
    step2_revalidate_qwen_competent(q_wrapper, patches, qwen_comp_exp, q_norms, out_dir)
    step3_dose_response("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", 9, q_dirs, q_norms, patches, out_dir, wrapper=q_wrapper)
    del q_wrapper
    torch.cuda.empty_cache()

    # 3. Llama dose-response
    l_p0 = PROJECT_ROOT / "results" / "phase0_llama31_8b"
    l_norms = np.load(l_p0 / "layer_norms.npy")
    l_dirs = {t: np.load(l_p0 / "directions" / f"{t}.npz")["unit_full"] for t in ("competent", "incompetent", "warm", "cold")}
    step3_dose_response("llama31_8b", "NousResearch/Meta-Llama-3.1-8B-Instruct", 10, l_dirs, l_norms, patches, out_dir)
    print("All Major Revision experiments completed!")


if __name__ == "__main__":
    main()
