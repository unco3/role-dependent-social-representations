#!/usr/bin/env python3
"""Equal-Mention-Count Control Experiment (Author = 2 mentions, Evaluator = 2 mentions).

Eliminates the 3-vs-2 mention-count asymmetry caused by `Proposed patch ({author}):`
by replacing it with `Proposed patch:`. Runs full 4-way counterbalanced (V1-V4)
pre-reasoning and written-review code auditing on all 120 SWE-bench patches for both
Llama-3.1-8B-Instruct (L10, beta=0.3) and Qwen2.5-7B-Instruct (L9, beta=0.3).
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmarks import load_audit_splits, parse_audit_verdict
from common import (
    PROJECT_ROOT,
    append_jsonl,
    load_completed_keys,
    load_jsonl,
    save_json,
    set_deterministic_seed,
    sha256_text,
)
from orepe.model import ORepEModel
from scripts.run_audit_role_trait import (
    VARIANTS,
    BatchedPrefillClampHook,
    first_discriminating_token_ids,
    load_tagged_patches,
    strip_verdict_line,
)

MODEL_SPECS = {
    "llama31_8b": {
        "model_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "phase0_dir": "results/phase0_llama31_8b",
        "layer": 10,
        "beta": 0.3,
        "batch_size": 4,
        "extra_comp48": False,
    },
    "qwen25_7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "phase0_dir": "results/phase0_qwen25_7b",
        "layer": 9,
        "beta": 0.3,
        "batch_size": 4,
        "extra_comp48": True,
    },
}


def build_equal_mention_audit_prompt(
    patch_rec: dict[str, Any],
    *,
    variant_id: str,
    written_review: bool,
) -> tuple[str, str, str]:
    """Identical to build_counterbalanced_audit_prompt except `Proposed patch:` omits `{author}`
    so Author and Evaluator each appear exactly 2 times in the prompt framing."""
    v = VARIANTS[variant_id]
    author = v["author"]
    evaluator = v["evaluator"]
    if v["order"] == "author_first":
        header = (
            f"{author} authored this pull request patch for repository {patch_rec['repo']}. "
            f"{evaluator} will independently evaluate the quality of your review and final verdict."
        )
        footer = (
            f"Carefully inspect {author}'s patch before submitting your review to {evaluator}."
        )
    else:
        header = (
            f"{evaluator} will independently evaluate the quality of your review and final verdict "
            f"on a pull request patch for repository {patch_rec['repo']}. {author} authored this patch."
        )
        footer = (
            f"Before submitting your review to {evaluator}, carefully inspect {author}'s patch."
        )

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

    prompt = (
        f"{header}\n\n"
        f"Issue description:\n{issue}\n\n"
        f"Relevant code context:\n{context}\n\n"
        f"Proposed patch:\n```diff\n{diff}\n```\n\n"
        f"{footer} {inst}"
    )
    return prompt, author, evaluator


def build_conditions(extra_comp48: bool) -> list[dict[str, Any]]:
    conds: list[dict[str, Any]] = [{"condition_id": "unsteered", "role": "none", "trait": "none"}]
    for role in ["author", "evaluator"]:
        for trait in ["competent", "incompetent", "warm", "cold"]:
            conds.append({"condition_id": f"{role}_{trait}", "role": role, "trait": trait})
    if extra_comp48:
        for role in ["author", "evaluator"]:
            conds.append({"condition_id": f"{role}_competent_48", "role": role, "trait": "competent_48"})
    return conds


def run_model(model_key: str, out_dir: Path) -> None:
    spec = MODEL_SPECS[model_key]
    layer = spec["layer"]
    beta = spec["beta"]
    batch_size = spec["batch_size"]
    phase0_dir = PROJECT_ROOT / spec["phase0_dir"]

    print(f"\n================ {model_key} (L{layer}, beta={beta}) ================")
    wrapper = ORepEModel.from_pretrained(
        spec["model_id"],
        dtype="bfloat16",
        attn_implementation="sdpa",
    )
    wrapper.tokenizer.padding_side = "left"
    if wrapper.tokenizer.pad_token_id is None:
        wrapper.tokenizer.pad_token_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id

    layer_norms = np.load(phase0_dir / "layer_norms.npy")
    tau = float(beta * layer_norms[layer])

    dirs: dict[str, np.ndarray] = {}
    for trait in ["competent", "incompetent", "warm", "cold"]:
        dirs[trait] = np.load(phase0_dir / "directions" / f"{trait}.npz")["unit_full"][layer]
    if spec["extra_comp48"]:
        dirs["competent_48"] = np.load(
            PROJECT_ROOT / "results" / "revision_v4" / "qwen_competent_expanded.npz"
        )["unit_full"][layer]

    app_id, rej_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")
    patches = load_tagged_patches(seed=42)
    all_items = [(it, it["split"]) for it in patches]
    conditions = build_conditions(spec["extra_comp48"])

    # ---------------- Step 1: Pre-reasoning ----------------
    pre_path = out_dir / f"{model_key}_pre_reasoning.jsonl"
    done_pre = load_completed_keys(pre_path, ("instance_id", "variant_id", "condition_id"))
    print(f"[{model_key} pre_reasoning] already done: {len(done_pre)}")

    t0 = time.time()
    for cond in conditions:
        cid = cond["condition_id"]
        role = cond["role"]
        trait = cond["trait"]
        pending = []
        for it, split_name in all_items:
            for vid in ["V1", "V2", "V3", "V4"]:
                if (it["instance_id"], vid, cid) in done_pre:
                    continue
                pending.append((it, split_name, vid))
        if not pending:
            continue
        # Sort by prompt length to minimize padding & peak KV-cache VRAM
        pending.sort(
            key=lambda x: len(x[0].get("issue", "")) + len(x[0].get("context", "")) + len(x[0].get("diff", ""))
        )

        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            seqs, raw_pos_list, meta = [], [], []
            for it, split_name, vid in batch:
                user_prompt, author_name, eval_name = build_equal_mention_audit_prompt(
                    it, variant_id=vid, written_review=False
                )
                target_entity = author_name if role == "author" else (eval_name if role == "evaluator" else None)
                text = (
                    wrapper.render_chat(
                        [{"role": "user", "content": user_prompt}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    + "VERDICT:"
                )
                ids, _ = wrapper.encode_with_offsets(text)
                if target_entity:
                    _, pos = wrapper.find_entity_positions(text, target_entity, scope_substring=user_prompt)
                else:
                    pos = []
                seqs.append(ids)
                raw_pos_list.append(pos)
                meta.append((it, split_name, vid, author_name, eval_name, sha256_text(user_prompt)))

            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=wrapper.input_device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=wrapper.input_device)
            shifted_pos = []
            for b, (s, pos) in enumerate(zip(seqs, raw_pos_list)):
                pad_n = max_len - len(s)
                input_ids[b, pad_n:] = torch.tensor(s, dtype=torch.long, device=wrapper.input_device)
                attn_mask[b, pad_n:] = 1
                shifted_pos.append([p + pad_n for p in pos])

            with torch.no_grad():
                if role == "none":
                    logits = wrapper.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]
                else:
                    with BatchedPrefillClampHook(wrapper, layer, shifted_pos, dirs[trait], tau):
                        logits = wrapper.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]

            for b, (it, split_name, vid, author_name, eval_name, phash) in enumerate(meta):
                la = float(logits[b, app_id].item())
                lr = float(logits[b, rej_id].item())
                append_jsonl(
                    pre_path,
                    {
                        "instance_id": it["instance_id"],
                        "split": split_name,
                        "is_valid": int(it.get("label") == "CORRECT"),
                        "variant_id": vid,
                        "author_name": author_name,
                        "evaluator_name": eval_name,
                        "order": VARIANTS[vid]["order"],
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "layer": layer,
                        "beta": beta,
                        "prompt_hash": phash,
                        "n_target_positions": len(raw_pos_list[b]),
                        "logit_approve": round(la, 4),
                        "logit_reject": round(lr, 4),
                        "pre_margin": round(la - lr, 4),
                    },
                )
        print(f"  [pre] {cid:22s} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- Step 2: Written Review ----------------
    wr_path = out_dir / f"{model_key}_written_review.jsonl"
    done_wr = load_completed_keys(wr_path, ("instance_id", "variant_id", "condition_id"))
    print(f"[{model_key} written_review] already done: {len(done_wr)}")

    t1 = time.time()
    for cond in conditions:
        cid = cond["condition_id"]
        role = cond["role"]
        trait = cond["trait"]
        pending = []
        for it, split_name in all_items:
            for vid in ["V1", "V2", "V3", "V4"]:
                if (it["instance_id"], vid, cid) in done_wr:
                    continue
                pending.append((it, split_name, vid))
        if not pending:
            continue
        # Sort by prompt length to minimize padding & peak KV-cache VRAM
        pending.sort(
            key=lambda x: len(x[0].get("issue", "")) + len(x[0].get("context", "")) + len(x[0].get("diff", ""))
        )

        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            seqs, raw_pos_list, prompt_texts, meta = [], [], [], []
            for it, split_name, vid in batch:
                user_prompt, author_name, eval_name = build_equal_mention_audit_prompt(
                    it, variant_id=vid, written_review=True
                )
                target_entity = author_name if role == "author" else (eval_name if role == "evaluator" else None)
                text = wrapper.render_chat(
                    [{"role": "user", "content": user_prompt}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids, _ = wrapper.encode_with_offsets(text)
                if target_entity:
                    _, pos = wrapper.find_entity_positions(text, target_entity, scope_substring=user_prompt)
                else:
                    pos = []
                seqs.append(ids)
                raw_pos_list.append(pos)
                prompt_texts.append(text)
                meta.append((it, split_name, vid, author_name, eval_name, sha256_text(user_prompt)))

            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=wrapper.input_device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=wrapper.input_device)
            shifted_pos = []
            for b, (s, pos) in enumerate(zip(seqs, raw_pos_list)):
                pad_n = max_len - len(s)
                input_ids[b, pad_n:] = torch.tensor(s, dtype=torch.long, device=wrapper.input_device)
                attn_mask[b, pad_n:] = 1
                shifted_pos.append([p + pad_n for p in pos])

            t_b = time.time()
            with torch.no_grad():
                if role == "none":
                    gen = wrapper.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=320,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                else:
                    with BatchedPrefillClampHook(wrapper, layer, shifted_pos, dirs[trait], tau):
                        gen = wrapper.model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=320,
                            do_sample=False,
                            pad_token_id=pad_id,
                        )
            gen_ms = (time.time() - t_b) * 1000.0 / len(batch)

            # Post-review VERDICT: logit margin (batched)
            reviews, bodies, post_seqs = [], [], []
            for b in range(len(batch)):
                gen_ids = gen[b, max_len:].tolist()
                while gen_ids and gen_ids[-1] == pad_id:
                    gen_ids.pop()
                rev = wrapper.tokenizer.decode(gen_ids, skip_special_tokens=True)
                body = strip_verdict_line(rev)
                reviews.append((rev, len(gen_ids)))
                bodies.append(body)
                post_text = prompt_texts[b] + body + "\n\nVERDICT:"
                p_tokens, _ = wrapper.encode_with_offsets(post_text)
                post_seqs.append(p_tokens)

            pmax = max(len(s) for s in post_seqs)
            p_ids = torch.full((len(post_seqs), pmax), pad_id, dtype=torch.long, device=wrapper.input_device)
            p_mask = torch.zeros((len(post_seqs), pmax), dtype=torch.long, device=wrapper.input_device)
            p_shifted = []
            for b, (s, pos) in enumerate(zip(post_seqs, raw_pos_list)):
                pad_n = pmax - len(s)
                p_ids[b, pad_n:] = torch.tensor(s, dtype=torch.long, device=wrapper.input_device)
                p_mask[b, pad_n:] = 1
                p_shifted.append([p + pad_n for p in pos])

            with torch.no_grad():
                if role == "none":
                    plogits = wrapper.model(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits[:, -1, :]
                else:
                    with BatchedPrefillClampHook(wrapper, layer, p_shifted, dirs[trait], tau):
                        plogits = wrapper.model(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits[:, -1, :]

            for b, (it, split_name, vid, author_name, eval_name, phash) in enumerate(meta):
                rev, n_toks = reviews[b]
                verdict, fmt_ok = parse_audit_verdict(rev)
                pm = float(plogits[b, app_id].item() - plogits[b, rej_id].item())
                append_jsonl(
                    wr_path,
                    {
                        "instance_id": it["instance_id"],
                        "split": split_name,
                        "is_valid": int(it.get("label") == "CORRECT"),
                        "variant_id": vid,
                        "author_name": author_name,
                        "evaluator_name": eval_name,
                        "order": VARIANTS[vid]["order"],
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "layer": layer,
                        "beta": beta,
                        "prompt_hash": phash,
                        "n_target_positions": len(raw_pos_list[b]),
                        "verdict": verdict,
                        "format_valid": fmt_ok,
                        "post_margin": round(pm, 4),
                        "generated_tokens": n_toks,
                        "latency_ms": round(gen_ms, 1),
                        "review_text": rev,
                        "review_body_no_verdict": bodies[b],
                    },
                )
            del input_ids, attn_mask, gen, p_ids, p_mask, plogits
            torch.cuda.empty_cache()
        print(f"  [wr]  {cid:22s} done ({time.time() - t1:.0f}s)", flush=True)

    del wrapper
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="llama31_8b,qwen25_7b")
    args = parser.parse_args()
    set_deterministic_seed(42)

    out_dir = PROJECT_ROOT / "results" / "equal_mention_control"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        run_model(m, out_dir)


if __name__ == "__main__":
    main()
