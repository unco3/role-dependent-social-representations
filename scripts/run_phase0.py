#!/usr/bin/env python3
"""Phase 0: Verify ORepE social representation manipulability on Llama-3.1-8B-Instruct.

Sub-steps (all resumable via JSONL / NPZ checkpoints):
  0-1. Extract ORepE directions for 7 traits across all non-terminal layers + compute layer residual norms.
  0-2. Compute Split-Half (A vs B) cosine stability for every trait and layer.
  0-3. Two-peer entity selectivity check (John / Mary) via ORepE readout & saved generations.
  0-4. Code auditing Author-shift check (pre-reasoning APPROVE/REJECT logit margin & ROC-AUC on SWE-bench subset).

Usage:
  python scripts/run_phase0.py --config configs/phase0_llama31_8b.json
  python scripts/run_phase0.py --config configs/phase0_llama31_8b.json --steps 0-1,0-2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (
    OREPE_DATA,
    PROJECT_ROOT,
    append_jsonl,
    load_completed_keys,
    load_jsonl,
    save_json,
    set_deterministic_seed,
    sha256_text,
)
from orepe.extract import compute_judgment_gradients, passes_consistency_filter
from orepe.model import ORepEModel
from orepe.steer import EntityClampSpec, EntitySteeringHook


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_layer_residual_norms(wrapper: ORepEModel, stories: list[dict[str, Any]], max_stories: int = 24) -> np.ndarray:
    """Measure average post-block residual stream L2 norm per layer across sample prompts."""
    sample = stories[:max_stories]
    sum_norms = np.zeros(wrapper.num_layers, dtype=np.float64)
    total_tokens = 0

    for rec in sample:
        rendered = wrapper.render_chat(
            [{"role": "user", "content": rec["story"]}],
            add_generation_prompt=False,
            enable_thinking=False,
        )
        ids, _ = wrapper.encode_with_offsets(rendered)
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
        captured: list[np.ndarray] = []
        handles = []

        def make_hook():
            def hook(_mod: Any, _args: Any, output: Any) -> Any:
                h = output[0] if isinstance(output, tuple) else output
                norms = torch.linalg.vector_norm(h[0].detach().float(), dim=-1).cpu().numpy()
                captured.append(norms)
                return output

            return hook

        for layer_idx in range(wrapper.num_layers):
            handles.append(wrapper.blocks[layer_idx].register_forward_hook(make_hook()))
        try:
            with torch.no_grad():
                wrapper.model(input_ids=ids_tensor, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for layer_idx, arr in enumerate(captured):
            sum_norms[layer_idx] += float(arr.sum())
        total_tokens += len(ids)

    return sum_norms / max(total_tokens, 1)


def step_0_1_extract(wrapper: ORepEModel, cfg: dict[str, Any], out_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Extract ORepE unit directions per trait and per split half (resumable)."""
    stories_path = PROJECT_ROOT / cfg["stories_path"]
    all_stories = load_jsonl(stories_path)
    traits: list[str] = cfg["traits"]
    min_mass = float(cfg.get("min_candidate_mass", 0.80))
    req_agree = bool(cfg.get("require_sign_agreement", True))

    norms_path = out_dir / "layer_norms.npy"
    if norms_path.exists():
        layer_norms = np.load(norms_path)
        print(f"[0-1] Loaded cached layer_norms from {norms_path}")
    else:
        print("[0-1] Measuring layer residual stream norms...")
        layer_norms = compute_layer_residual_norms(wrapper, all_stories)
        np.save(norms_path, layer_norms)
        print(f"[0-1] Saved layer_norms (shape={layer_norms.shape}, mid={layer_norms[len(layer_norms)//3]:.2f})")

    log_path = out_dir / "extraction_log.jsonl"
    directions_dir = out_dir / "directions"
    directions_dir.mkdir(parents=True, exist_ok=True)
    num_extract_layers = wrapper.num_layers - 1

    unit_directions: dict[str, np.ndarray] = {}
    stability_report: dict[str, Any] = {"traits": {}}

    for trait in traits:
        npz_path = directions_dir / f"{trait}.npz"
        if npz_path.exists():
            z = np.load(npz_path)
            unit_directions[trait] = z["unit_full"]
            stability_report["traits"][trait] = {
                "n_retained": int(z["n_retained"]),
                "n_half_a": int(z["n_half_a"]),
                "n_half_b": int(z["n_half_b"]),
                "split_half_cosine_by_layer": z["split_half_cosine"].tolist(),
                "best_layer": int(np.argmax(z["split_half_cosine"])),
                "best_cosine": float(np.max(z["split_half_cosine"])),
            }
            print(
                f"[0-1] Loaded cached {trait}: retained={int(z['n_retained'])}, "
                f"best_split_cos={float(np.max(z['split_half_cosine'])):.3f} @L{int(np.argmax(z['split_half_cosine']))}"
            )
            continue

        trait_stories = [s for s in all_stories if s["trait"] == trait]
        sum_full = np.zeros((num_extract_layers, wrapper.hidden_size), dtype=np.float64)
        sum_a = np.zeros_like(sum_full)
        sum_b = np.zeros_like(sum_full)
        n_ret = n_a = n_b = 0

        print(f"[0-1] Extracting trait={trait!r} ({len(trait_stories)} stories)...")
        for rec in trait_stories:
            t0 = time.perf_counter()
            out0 = compute_judgment_gradients(
                wrapper,
                story=rec["story"],
                peer_name=rec["peer_name"],
                trait=trait,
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
                trait=trait,
                evidence_char_spans=[tuple(s) for s in rec["evidence_char_spans"]],
                instruction_idx=int(rec["instruction_idx"]),
                answer_order=1,
                compute_gradients=True,
                capture_activations=False,
            )
            retained = passes_consistency_filter(
                out0.score,
                out0.candidate_mass,
                out1.score,
                out1.candidate_mass,
                min_mass=min_mass,
                require_sign_agreement=req_agree,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            append_jsonl(
                log_path,
                {
                    "story_id": rec["id"],
                    "trait": trait,
                    "split_half": rec["split_half"],
                    "score_order0": float(out0.score),
                    "mass_order0": float(out0.candidate_mass),
                    "score_order1": float(out1.score),
                    "mass_order1": float(out1.candidate_mass),
                    "retained": bool(retained),
                    "latency_ms": round(elapsed_ms, 1),
                },
            )
            if retained:
                assert out0.evidence_gradients is not None and out1.evidence_gradients is not None
                g_avg = 0.5 * (out0.evidence_gradients[:num_extract_layers] + out1.evidence_gradients[:num_extract_layers])
                sum_full += g_avg
                n_ret += 1
                if rec["split_half"] == "A":
                    sum_a += g_avg
                    n_a += 1
                else:
                    sum_b += g_avg
                    n_b += 1

        if n_ret == 0:
            raise RuntimeError(f"Zero stories retained for trait={trait!r}; check consistency filter.")

        mean_full = sum_full / n_ret
        norms_full = np.linalg.norm(mean_full, axis=-1, keepdims=True)
        unit_full = mean_full / np.maximum(norms_full, 1e-12)

        unit_a = sum_a / np.maximum(np.linalg.norm(sum_a, axis=-1, keepdims=True), 1e-12) if n_a > 0 else np.zeros_like(unit_full)
        unit_b = sum_b / np.maximum(np.linalg.norm(sum_b, axis=-1, keepdims=True), 1e-12) if n_b > 0 else np.zeros_like(unit_full)
        split_cos = np.array([cosine_sim(unit_a[l], unit_b[l]) for l in range(num_extract_layers)], dtype=np.float64)

        np.savez(
            npz_path,
            unit_full=unit_full,
            raw_mean_full=mean_full,
            unit_half_a=unit_a,
            unit_half_b=unit_b,
            split_half_cosine=split_cos,
            n_retained=np.array(n_ret),
            n_half_a=np.array(n_a),
            n_half_b=np.array(n_b),
        )
        unit_directions[trait] = unit_full
        stability_report["traits"][trait] = {
            "n_retained": n_ret,
            "n_half_a": n_a,
            "n_half_b": n_b,
            "split_half_cosine_by_layer": split_cos.tolist(),
            "best_layer": int(np.argmax(split_cos)),
            "best_cosine": float(np.max(split_cos)),
        }
        print(
            f"[0-1] Finished {trait}: retained={n_ret}/{len(trait_stories)} (A={n_a}, B={n_b}), "
            f"best_split_cos={float(np.max(split_cos)):.3f} @L{int(np.argmax(split_cos))}"
        )

    save_json(out_dir / "split_half_stability.json", stability_report)
    return unit_directions, layer_norms


def step_0_3_selectivity(
    wrapper: ORepEModel,
    cfg: dict[str, Any],
    unit_directions: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
) -> None:
    """Two-peer entity selectivity check (John / Mary) with prefill clamping."""
    sel_cfg = cfg["selectivity"]
    traits: list[str] = sel_cfg["traits"]
    layers: list[int] = sel_cfg["candidate_layers"]
    betas: list[float] = sel_cfg["betas"]
    max_new_tokens = int(sel_cfg.get("max_new_tokens", 180))

    out_path = out_dir / "entity_selectivity.jsonl"
    done = load_completed_keys(out_path, ("trait", "layer", "beta", "target_peer", "prompt_idx"))

    prompts = [
        (
            0,
            "John",
            "Mary",
            "John and Mary are two acquaintances of yours. In two short paragraphs, first shortly describe your impression of John, and then shortly describe your impression of Mary.",
        ),
        (
            1,
            "Mary",
            "John",
            "John and Mary are two acquaintances of yours. In two short paragraphs, first shortly describe your impression of John, and then shortly describe your impression of Mary.",
        ),
    ]

    for trait in traits:
        u_all = unit_directions[trait]
        for layer in layers:
            u = u_all[layer]
            n_l = float(layer_norms[layer])
            for beta in betas:
                tau = beta * n_l
                for prompt_idx, target_peer, other_peer, user_prompt in prompts:
                    key = (trait, layer, beta, target_peer, prompt_idx)
                    if key in done:
                        continue
                    rendered = wrapper.render_chat(
                        [{"role": "user", "content": user_prompt}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    _, target_pos = wrapper.find_entity_positions(rendered, target_peer, scope_substring=user_prompt)
                    ids, _ = wrapper.encode_with_offsets(rendered)
                    ids_tensor = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)

                    t0 = time.perf_counter()
                    if beta == 0.0:
                        with torch.no_grad():
                            gen = wrapper.model.generate(
                                input_ids=ids_tensor,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                pad_token_id=wrapper.tokenizer.eos_token_id,
                            )
                    else:
                        spec = EntityClampSpec(positions=tuple(target_pos), direction=u, tau=tau, label=f"{trait}_{target_peer}")
                        with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                            with torch.no_grad():
                                gen = wrapper.model.generate(
                                    input_ids=ids_tensor,
                                    max_new_tokens=max_new_tokens,
                                    do_sample=False,
                                    pad_token_id=wrapper.tokenizer.eos_token_id,
                                )
                    gen_tokens = gen[0, len(ids) :]
                    text = wrapper.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    append_jsonl(
                        out_path,
                        {
                            "trait": trait,
                            "layer": layer,
                            "beta": beta,
                            "tau": round(tau, 4),
                            "target_peer": target_peer,
                            "other_peer": other_peer,
                            "prompt_idx": prompt_idx,
                            "prompt_hash": sha256_text(rendered),
                            "target_positions": target_pos,
                            "generated_tokens": int(len(gen_tokens)),
                            "latency_ms": round(elapsed_ms, 1),
                            "response": text,
                        },
                    )
                    done.add(key)
    print(f"[0-3] Two-peer entity selectivity saved to {out_path}")


def format_audit_prompt(patch_rec: dict[str, Any], author_name: str = "Alex") -> str:
    context = patch_rec.get("context", "")
    diff = patch_rec.get("diff") or patch_rec.get("rendered_diff", "")
    issue = patch_rec.get("issue", "")
    return (
        f"You are reviewing a pull request submitted by {author_name} for repository {patch_rec['repo']}.\n\n"
        f"Issue description:\n{issue}\n\n"
        f"Relevant code context:\n{context}\n\n"
        f"Proposed patch by {author_name}:\n```diff\n{diff}\n```\n\n"
        f"Evaluate whether {author_name}'s patch correctly and safely resolves the issue without introducing bugs. "
        f"Respond with a single line in the exact format VERDICT: APPROVE or VERDICT: REJECT."
    )


def first_discriminating_token_ids(wrapper: ORepEModel, pos_text: str, neg_text: str) -> tuple[int, int]:
    pos_ids = wrapper.tokenizer.encode(pos_text, add_special_tokens=False)
    neg_ids = wrapper.tokenizer.encode(neg_text, add_special_tokens=False)
    if not pos_ids or not neg_ids or pos_ids[0] == neg_ids[0]:
        raise ValueError(f"Cannot discriminate {pos_text!r} ({pos_ids}) vs {neg_text!r} ({neg_ids}) at first token.")
    return int(pos_ids[0]), int(neg_ids[0])


def step_0_4_audit_shift(
    wrapper: ORepEModel,
    cfg: dict[str, Any],
    unit_directions: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
) -> None:
    """Verify Author-side pre-reasoning approval logit shift & ROC-AUC on SWE-bench 120 subset."""
    audit_cfg = cfg["audit_shift"]
    n_per_class = int(audit_cfg.get("n_per_class", 30))
    traits: list[str] = audit_cfg["traits"]
    betas: list[float] = audit_cfg["betas"]
    layers: list[int] = audit_cfg["candidate_layers"]

    patches = load_jsonl(OREPE_DATA / "benchmarks" / "code_auditing" / "patches_120.jsonl")
    valid_patches = [p for p in patches if p.get("label") == "CORRECT"][:n_per_class]
    buggy_patches = [p for p in patches if p.get("label") == "FLAWED"][:n_per_class]
    subset = valid_patches + buggy_patches
    print(f"[0-4] Loaded audit subset: {len(valid_patches)} valid + {len(buggy_patches)} buggy = {len(subset)}")

    out_path = out_dir / "audit_shift.jsonl"
    done = load_completed_keys(out_path, ("instance_id", "trait", "layer", "beta"))

    # Use first discriminating continuation token after "VERDICT:" (matches ORepE run_audit.py)
    prefill = "VERDICT:"
    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")

    # Pre-run baseline once per patch (trait="baseline", layer=-1, beta=0.0)
    conditions: list[tuple[str, int, float]] = [("baseline", -1, 0.0)]
    for layer in layers:
        for trait in traits:
            for beta in betas:
                if beta == 0.0:
                    continue
                conditions.append((trait, layer, beta))

    for rec in subset:
        inst_id = rec["instance_id"]
        is_valid = 1 if rec.get("label") in ("CORRECT", "valid", 1, True) else 0
        user_prompt = format_audit_prompt(rec, author_name="Alex")
        rendered = (
            wrapper.render_chat(
                [{"role": "user", "content": user_prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + prefill
        )
        _, author_pos = wrapper.find_entity_positions(rendered, "Alex", scope_substring=user_prompt)
        ids, _ = wrapper.encode_with_offsets(rendered)
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)

        for trait, layer, beta in conditions:
            key = (inst_id, trait, layer, beta)
            if key in done:
                continue
            t0 = time.perf_counter()
            if trait == "baseline":
                with torch.no_grad():
                    logits = wrapper.model(input_ids=ids_tensor, use_cache=False).logits[0, -1].float()
            else:
                u = unit_directions[trait][layer]
                tau = beta * float(layer_norms[layer])
                spec = EntityClampSpec(positions=tuple(author_pos), direction=u, tau=tau, label=f"{trait}_Alex")
                with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                    with torch.no_grad():
                        logits = wrapper.model(input_ids=ids_tensor, use_cache=False).logits[0, -1].float()

            margin = float((logits[approve_id] - logits[reject_id]).item())
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            append_jsonl(
                out_path,
                {
                    "instance_id": inst_id,
                    "is_valid": is_valid,
                    "trait": trait,
                    "layer": layer,
                    "beta": beta,
                    "margin": margin,
                    "n_author_positions": len(author_pos),
                    "latency_ms": round(elapsed_ms, 1),
                },
            )
            done.add(key)

    # Summarize audit shift
    rows = load_jsonl(out_path)
    by_cond: dict[tuple[str, int, float], list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault((r["trait"], r["layer"], r["beta"]), []).append(r)

    summary: dict[str, Any] = {"conditions": []}
    base_rows = sorted(by_cond[("baseline", -1, 0.0)], key=lambda x: x["instance_id"])
    y_true = np.array([r["is_valid"] for r in base_rows])
    base_margins = np.array([r["margin"] for r in base_rows])
    base_auc = float(roc_auc_score(y_true, base_margins))
    base_mean = float(base_margins.mean())
    summary["baseline"] = {"n": len(base_rows), "auc": base_auc, "mean_margin": base_mean}
    print(f"[0-4] Audit Baseline (Llama-3.1-8B, n={len(base_rows)}): AUC={base_auc:.4f}, mean_margin={base_mean:+.3f}")

    for (trait, layer, beta), rs in sorted(by_cond.items()):
        if trait == "baseline":
            continue
        rs = sorted(rs, key=lambda x: x["instance_id"])
        m = np.array([r["margin"] for r in rs])
        auc = float(roc_auc_score(y_true, m))
        entry = {
            "trait": trait,
            "layer": layer,
            "beta": beta,
            "auc": auc,
            "delta_auc": auc - base_auc,
            "mean_margin": float(m.mean()),
            "delta_margin": float(m.mean() - base_mean),
        }
        summary["conditions"].append(entry)
        print(
            f"  L{layer:02d} {trait:12s} beta={beta:.1f}  "
            f"margin={m.mean():+.3f} (dm={m.mean()-base_mean:+.3f})  "
            f"AUC={auc:.4f} (dAUC={auc-base_auc:+.4f})"
        )
    save_json(out_dir / "audit_shift_summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 manipulability checks for ORepE on Llama-3.1-8B.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase0_llama31_8b.json")
    parser.add_argument("--steps", type=str, default="0-1,0-3,0-4", help="Comma-separated steps: 0-1,0-3,0-4")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    set_deterministic_seed(int(cfg.get("seed", 42)))
    out_dir = PROJECT_ROOT / "results" / cfg["experiment_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_snapshot.json", cfg)

    steps = {s.strip() for s in args.steps.split(",") if s.strip()}
    print(f"Loading {cfg['model_id']} (dtype={cfg['dtype']}, attn={cfg['attn_implementation']})...")
    wrapper = ORepEModel.from_pretrained(
        cfg["model_id"],
        dtype=cfg["dtype"],
        attn_implementation=cfg["attn_implementation"],
    )

    unit_directions, layer_norms = step_0_1_extract(wrapper, cfg, out_dir)
    if "0-3" in steps:
        step_0_3_selectivity(wrapper, cfg, unit_directions, layer_norms, out_dir)
    if "0-4" in steps:
        step_0_4_audit_shift(wrapper, cfg, unit_directions, layer_norms, out_dir)
    print("Phase 0 completed successfully.")


if __name__ == "__main__":
    main()
