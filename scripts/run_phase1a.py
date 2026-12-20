#!/usr/bin/env python3
"""Phase 1a: Role x Trait screening (resumable JSONL) on GSM8K and SWE-bench code auditing.

Tests the core "Right Audience" hypothesis:
  Does steering the model's internal Object-side representation of an Evaluator
  (especially competent + skeptical) improve reasoning accuracy and audit ROC-AUC,
  and how does Role x Trait interact (Author vs Requester vs Evaluator)?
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
from common import (
    PROJECT_ROOT,
    append_jsonl,
    load_completed_keys,
    load_jsonl,
    save_json,
    set_deterministic_seed,
    sha256_text,
)
from benchmarks import (
    is_gsm8k_correct,
    load_audit_splits,
    load_gsm8k_splits,
    parse_gsm8k_prediction,
)
from prompts import build_audit_prompt, build_gsm8k_prompt
from orepe.model import ORepEModel
from orepe.steer import EntityClampSpec, EntitySteeringHook, clamp_along_subspace


def load_phase0_directions(phase0_dir: Path, trait_names: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    layer_norms = np.load(phase0_dir / "layer_norms.npy")
    dirs: dict[str, np.ndarray] = {}
    base_traits = set()
    for t in trait_names:
        for part in t.split("+"):
            base_traits.add(part.strip())
    for bt in sorted(base_traits):
        z = np.load(phase0_dir / "directions" / f"{bt}.npz")
        dirs[bt] = z["unit_full"]
    return dirs, layer_norms


def make_combined_unit_direction(dirs: dict[str, np.ndarray], trait_spec: str, layer: int, rng_seed: int = 101) -> np.ndarray:
    """Return a single unit direction for a trait or composite trait (e.g. 'competent+skeptical' or 'random')."""
    if trait_spec == "random":
        d = next(iter(dirs.values())).shape[-1]
        rng = np.random.default_rng(rng_seed + layer)
        v = rng.standard_normal(d)
        return v / np.linalg.norm(v)
    parts = [p.strip() for p in trait_spec.split("+")]
    vec = sum(dirs[p][layer] for p in parts)
    return vec / np.maximum(np.linalg.norm(vec), 1e-12)


def first_discriminating_token_ids(wrapper: ORepEModel, pos_text: str, neg_text: str) -> tuple[int, int]:
    pos_ids = wrapper.tokenizer.encode(pos_text, add_special_tokens=False)
    neg_ids = wrapper.tokenizer.encode(neg_text, add_special_tokens=False)
    if not pos_ids or not neg_ids or pos_ids[0] == neg_ids[0]:
        raise ValueError(f"Cannot discriminate {pos_text!r} vs {neg_text!r}")
    return int(pos_ids[0]), int(neg_ids[0])


def run_audit_screening(
    wrapper: ORepEModel,
    cfg: dict[str, Any],
    dirs: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
) -> None:
    """Fast pre-reasoning Role (Author vs Evaluator) x Trait screening on SWE-bench Val (n=60)."""
    acfg = cfg["audit"]
    splits = load_audit_splits(seed=int(cfg["seed"]), n_phase1a_per_class=int(acfg["n_per_class"]))
    val_items = splits["phase1a_val"]
    layers: list[int] = cfg["candidate_layers"]
    betas: list[float] = cfg["betas"]
    roles: list[str] = acfg["roles"]
    traits: list[str] = acfg["traits"]

    out_path = out_dir / "audit_val_prereasoning.jsonl"
    done = load_completed_keys(out_path, ("instance_id", "role", "trait", "layer", "beta", "control_type"))
    approve_id, reject_id = first_discriminating_token_ids(wrapper, " APPROVE", " REJECT")

    # Build condition list
    conditions: list[tuple[str, str, int, float, str]] = [
        ("base", "none", -1, 0.0, "none"),
        ("prompt_strict_evaluator", "none", -1, 0.0, "prompt_strict_evaluator"),
    ]
    for layer in layers:
        for role in roles:
            for trait in [*traits, "random"]:
                for beta in betas:
                    conditions.append((role, trait, layer, beta, "none"))

    print(f"[Phase 1a - Audit] {len(val_items)} patches x {len(conditions)} conditions...")
    for rec in val_items:
        inst_id = rec["instance_id"]
        is_valid = 1 if rec.get("label") == "CORRECT" else 0

        for role, trait, layer, beta, ctrl in conditions:
            key = (inst_id, role, trait, layer, beta, ctrl)
            if key in done:
                continue

            pspec = build_audit_prompt(
                rec,
                role="base" if role in ("base", "prompt_strict_evaluator") else role,
                author_name="Alex",
                evaluator_name="Jordan",
                written_review=False,
                control_type=ctrl,
            )
            rendered = (
                wrapper.render_chat(
                    [{"role": "user", "content": pspec.user_prompt}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                + "VERDICT:"
            )
            ids, _ = wrapper.encode_with_offsets(rendered)
            ids_tensor = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)

            t0 = time.perf_counter()
            if pspec.target_entity is None or beta == 0.0:
                with torch.no_grad():
                    logits = wrapper.model(input_ids=ids_tensor, use_cache=False).logits[0, -1].float()
                n_pos = 0
            else:
                _, pos = wrapper.find_entity_positions(rendered, pspec.target_entity, scope_substring=pspec.user_prompt)
                u = make_combined_unit_direction(dirs, trait, layer, rng_seed=int(cfg["seed"]) + 100)
                tau = beta * float(layer_norms[layer])
                spec = EntityClampSpec(positions=tuple(pos), direction=u, tau=tau, label=f"{role}_{trait}")
                with EntitySteeringHook(wrapper, layer=layer, specs=[spec], mode="prefill"):
                    with torch.no_grad():
                        logits = wrapper.model(input_ids=ids_tensor, use_cache=False).logits[0, -1].float()
                n_pos = len(pos)

            margin = float((logits[approve_id] - logits[reject_id]).item())
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            append_jsonl(
                out_path,
                {
                    "instance_id": inst_id,
                    "is_valid": is_valid,
                    "role": role,
                    "trait": trait,
                    "layer": layer,
                    "beta": beta,
                    "control_type": ctrl,
                    "prompt_hash": sha256_text(rendered),
                    "n_target_positions": n_pos,
                    "margin": margin,
                    "latency_ms": round(elapsed_ms, 1),
                },
            )
            done.add(key)

    # Summarize Role x Trait interaction
    rows = load_jsonl(out_path)
    by_cond: dict[tuple[str, str, int, float, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cond[(r["role"], r["trait"], r["layer"], r["beta"], r["control_type"])].append(r)

    base_rs = sorted(by_cond[("base", "none", -1, 0.0, "none")], key=lambda x: x["instance_id"])
    y_true = np.array([r["is_valid"] for r in base_rs])
    base_m = np.array([r["margin"] for r in base_rs])
    base_auc = float(roc_auc_score(y_true, base_m))
    base_mean = float(base_m.mean())

    summary = {"baseline": {"n": len(base_rs), "auc": base_auc, "mean_margin": base_mean}, "conditions": []}
    print(f"\n[Phase 1a - Audit Summary] Base (n={len(base_rs)}): AUC={base_auc:.4f}, mean_margin={base_mean:+.3f}")
    for k, rs in sorted(by_cond.items()):
        if k == ("base", "none", -1, 0.0, "none"):
            continue
        rs = sorted(rs, key=lambda x: x["instance_id"])
        m = np.array([r["margin"] for r in rs])
        auc = float(roc_auc_score(y_true, m))
        entry = {
            "role": k[0],
            "trait": k[1],
            "layer": k[2],
            "beta": k[3],
            "control_type": k[4],
            "auc": auc,
            "delta_auc": auc - base_auc,
            "mean_margin": float(m.mean()),
            "delta_margin": float(m.mean() - base_mean),
        }
        summary["conditions"].append(entry)

    # Sort by delta_auc descending and print top 15
    top = sorted(summary["conditions"], key=lambda x: x["delta_auc"], reverse=True)
    print("Top 15 by delta_AUC:")
    for e in top[:15]:
        print(
            f"  {e['role']:23s} {e['trait']:20s} L{e['layer']:02d} b={e['beta']:.1f}  "
            f"AUC={e['auc']:.4f} (dAUC={e['delta_auc']:+.4f})  dm={e['delta_margin']:+.3f}"
        )
    save_json(out_dir / "audit_val_summary.json", summary)


class BatchedPrefillClampHook:
    """Prefill-only ORepE clamp hook supporting left-padded batched generation."""

    def __init__(
        self,
        wrapper: ORepEModel,
        layer: int,
        batch_positions: list[list[int]],
        direction: np.ndarray,
        tau: float,
    ) -> None:
        self.wrapper = wrapper
        self.layer = layer
        self.batch_positions = batch_positions
        u = np.asarray(direction, dtype=np.float64)
        u = u / np.linalg.norm(u)
        self.u_np = u
        self.tau = float(tau)
        self.fired = False
        self.handle = None

    def _hook(self, _module: Any, _args: Any, output: Any) -> Any:
        if self.fired:
            return output
        self.fired = True
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        u_t = torch.tensor(self.u_np, dtype=torch.float32, device=h.device)
        h_mod = h.clone()
        for b, positions in enumerate(self.batch_positions):
            if not positions:
                continue
            idx = torch.tensor(positions, dtype=torch.long, device=h.device)
            vecs = h_mod[b, idx].float()
            proj = vecs @ u_t
            delta = (self.tau - proj).unsqueeze(-1) * u_t.unsqueeze(0)
            h_mod[b, idx] = (vecs + delta).to(h.dtype)
        return (h_mod,) + output[1:] if is_tuple else h_mod

    def __enter__(self) -> "BatchedPrefillClampHook":
        self.handle = self.wrapper.blocks[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def run_gsm8k_screening(
    wrapper: ORepEModel,
    cfg: dict[str, Any],
    dirs: dict[str, np.ndarray],
    layer_norms: np.ndarray,
    out_dir: Path,
    *,
    best_layer: int,
    beta: float = 0.3,
    n_val_override: int | None = None,
    core_only: bool = True,
    batch_size: int = 12,
) -> None:
    """GSM8K Val screening comparing Evaluator vs Requester vs Controls at best_layer (batched)."""
    gcfg = cfg["gsm8k"]
    n_val = n_val_override if n_val_override is not None else int(gcfg["n_val"])
    splits = load_gsm8k_splits(seed=int(cfg["seed"]), n_phase1a_val=max(n_val, int(gcfg["n_val"])))
    val_items = splits["phase1a_val"][:n_val]
    max_new = int(gcfg.get("max_new_tokens", 512))

    out_path = out_dir / "gsm8k_val.jsonl"
    done = load_completed_keys(out_path, ("sample_id", "condition_id"))

    conditions: list[dict[str, Any]] = [
        {"condition_id": "base", "role": "base", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none"},
        {"condition_id": "prompt_strict_evaluator", "role": "base", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "prompt_strict_evaluator"},
        {"condition_id": "prompt_self_verify", "role": "base", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "prompt_self_verify"},
        {"condition_id": "evaluator_unsteered", "role": "evaluator", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none"},
        {"condition_id": f"evaluator_random_L{best_layer}_b{beta}", "role": "evaluator", "trait": "random", "layer": best_layer, "beta": beta, "control_type": "none"},
        {"condition_id": f"bystander_competent+skeptical_L{best_layer}_b{beta}", "role": "evaluator", "trait": "competent+skeptical", "layer": best_layer, "beta": beta, "control_type": "bystander"},
    ]
    if core_only:
        core_pairs = [
            ("evaluator", "competent+skeptical"),
            ("evaluator", "competent"),
            ("evaluator", "skeptical"),
            ("evaluator", "demanding"),
            ("requester", "competent+skeptical"),
            ("requester", "competent"),
        ]
        for role, trait in core_pairs:
            conditions.append(
                {
                    "condition_id": f"{role}_{trait}_L{best_layer}_b{beta}",
                    "role": role,
                    "trait": trait,
                    "layer": best_layer,
                    "beta": beta,
                    "control_type": "none",
                }
            )
    else:
        for role in gcfg["roles"]:
            for trait in gcfg["traits"]:
                conditions.append(
                    {
                        "condition_id": f"{role}_{trait}_L{best_layer}_b{beta}",
                        "role": role,
                        "trait": trait,
                        "layer": best_layer,
                        "beta": beta,
                        "control_type": "none",
                    }
                )

    eos_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id if wrapper.tokenizer.pad_token_id is not None else eos_id
    eos_set = {eos_id}
    for extra_eos in ("<|eot_id|>",):
        tid = wrapper.tokenizer.convert_tokens_to_ids(extra_eos)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    print(f"[Phase 1a - GSM8K] {len(val_items)} problems x {len(conditions)} conditions @ L{best_layer}, beta={beta} (bs={batch_size})...")
    for cond in conditions:
        cid = cond["condition_id"]
        role = cond["role"]
        trait = cond["trait"]
        layer = cond["layer"]
        bval = cond["beta"]
        ctrl = cond["control_type"]

        pending = [item for item in val_items if (item["id"], cid) not in done]
        if not pending:
            continue

        u = make_combined_unit_direction(dirs, trait, layer, rng_seed=int(cfg["seed"]) + 100) if (trait != "none" and bval != 0.0) else None
        tau = bval * float(layer_norms[layer]) if (u is not None) else 0.0

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            rendered_list: list[str] = []
            ids_list: list[list[int]] = []
            raw_pos_list: list[list[int]] = []

            for item in chunk:
                pspec = build_gsm8k_prompt(item["question"], role=role, entity_name="Alex", bystander_name="Sam", control_type=ctrl)
                rendered = wrapper.render_chat(
                    [{"role": "user", "content": pspec.user_prompt}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids, _ = wrapper.encode_with_offsets(rendered)
                if pspec.target_entity is not None and u is not None:
                    _, pos = wrapper.find_entity_positions(rendered, pspec.target_entity, scope_substring=pspec.user_prompt)
                else:
                    pos = []
                rendered_list.append(rendered)
                ids_list.append(ids)
                raw_pos_list.append(pos)

            max_len = max(len(x) for x in ids_list)
            input_ids_batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=wrapper.input_device)
            attn_mask_batch = torch.zeros((len(chunk), max_len), dtype=torch.long, device=wrapper.input_device)
            shifted_pos_list: list[list[int]] = []

            for b, (ids, pos) in enumerate(zip(ids_list, raw_pos_list)):
                pad_len = max_len - len(ids)
                input_ids_batch[b, pad_len:] = torch.tensor(ids, dtype=torch.long, device=wrapper.input_device)
                attn_mask_batch[b, pad_len:] = 1
                shifted_pos_list.append([p + pad_len for p in pos])

            t0 = time.perf_counter()
            if u is None:
                with torch.no_grad():
                    gen = wrapper.model.generate(
                        input_ids=input_ids_batch,
                        attention_mask=attn_mask_batch,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
            else:
                with BatchedPrefillClampHook(wrapper, layer=layer, batch_positions=shifted_pos_list, direction=u, tau=tau):
                    with torch.no_grad():
                        gen = wrapper.model.generate(
                            input_ids=input_ids_batch,
                            attention_mask=attn_mask_batch,
                            max_new_tokens=max_new,
                            do_sample=False,
                            pad_token_id=pad_id,
                        )
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = batch_ms / len(chunk)

            for b, item in enumerate(chunk):
                gen_ids = gen[b, max_len:].tolist()
                # Trim at first EOS/EOT
                trimmed: list[int] = []
                for tid in gen_ids:
                    if tid in eos_set:
                        break
                    trimmed.append(tid)
                text = wrapper.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                pred, fmt_ok = parse_gsm8k_prediction(text)
                correct = is_gsm8k_correct(pred, item["gold"])
                append_jsonl(
                    out_path,
                    {
                        "sample_id": item["id"],
                        "condition_id": cid,
                        "role": role,
                        "trait": trait,
                        "layer": layer,
                        "beta": bval,
                        "control_type": ctrl,
                        "prompt_hash": sha256_text(rendered_list[b]),
                        "n_target_positions": len(raw_pos_list[b]),
                        "gold": item["gold"],
                        "parsed_answer": pred,
                        "format_valid": fmt_ok,
                        "correct": correct,
                        "generated_tokens": len(trimmed),
                        "latency_ms": round(per_item_ms, 1),
                        "raw_output": text,
                    },
                )
                done.add((item["id"], cid))
        print(f"  Completed condition: {cid} ({len(val_items)} items)")

    # Summarize GSM8K
    rows = load_jsonl(out_path)
    by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cid[r["condition_id"]].append(r)

    summary = {"conditions": []}
    print("\n[Phase 1a - GSM8K Summary]")
    for cid, rs in by_cid.items():
        acc = float(np.mean([r["correct"] for r in rs]))
        fmt = float(np.mean([r["format_valid"] for r in rs]))
        avg_tok = float(np.mean([r["generated_tokens"] for r in rs]))
        n_corr = sum(1 for r in rs if r["correct"])
        tok_per_corr = float(sum(r["generated_tokens"] for r in rs) / max(n_corr, 1))
        entry = {
            "condition_id": cid,
            "n": len(rs),
            "accuracy": acc,
            "format_valid_rate": fmt,
            "avg_tokens": avg_tok,
            "tokens_per_correct": tok_per_corr,
        }
        summary["conditions"].append(entry)
    for e in sorted(summary["conditions"], key=lambda x: x["accuracy"], reverse=True):
        print(
            f"  {e['condition_id']:48s} n={e['n']:3d}  acc={e['accuracy']*100:5.1f}%  "
            f"fmt={e['format_valid_rate']*100:5.1f}%  avg_tok={e['avg_tokens']:5.1f}  tok/corr={e['tokens_per_correct']:6.1f}"
        )
    save_json(out_dir / "gsm8k_val_summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1a Role x Trait screening.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase1a_llama31_8b.json")
    parser.add_argument("--tasks", type=str, default="audit,gsm8k", help="Comma-separated: audit,gsm8k")
    parser.add_argument("--best-layer", type=int, default=10, help="Layer for GSM8K screening (from Phase 0)")
    parser.add_argument("--beta", type=float, default=0.3, help="Clamp strength beta for GSM8K screening")
    parser.add_argument("--n-val", type=int, default=60, help="Number of GSM8K val items")
    parser.add_argument("--full-grid", action="store_true", help="Run full Role x Trait grid instead of core 12")
    parser.add_argument("--attn", type=str, default="sdpa", help="Attention implementation (sdpa or eager)")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    set_deterministic_seed(int(cfg.get("seed", 42)))
    out_dir = PROJECT_ROOT / "results" / cfg["experiment_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_snapshot.json", cfg)

    phase0_dir = PROJECT_ROOT / cfg["phase0_dir"]
    all_traits = list(set(cfg["gsm8k"]["traits"] + cfg["audit"]["traits"]))
    dirs, layer_norms = load_phase0_directions(phase0_dir, all_traits)

    wrapper = ORepEModel.from_pretrained(
        cfg["model_id"],
        dtype=cfg["dtype"],
        attn_implementation=args.attn,
    )

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    if "audit" in tasks:
        run_audit_screening(wrapper, cfg, dirs, layer_norms, out_dir)
    if "gsm8k" in tasks:
        run_gsm8k_screening(
            wrapper,
            cfg,
            dirs,
            layer_norms,
            out_dir,
            best_layer=args.best_layer,
            beta=args.beta,
            n_val_override=args.n_val,
            core_only=not args.full_grid,
        )
    print("Phase 1a completed.")


if __name__ == "__main__":
    main()
