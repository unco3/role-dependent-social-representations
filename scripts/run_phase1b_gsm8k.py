#!/usr/bin/env python3
"""Phase 1b: High-power statistical validation on disjoint GSM8K Test split (n=400).

Implements all Phase 1b requirements:
- Unified unseen entity name ("Jordan") across all roles and interventions.
- 14 conditions: base, prompt_strict_evaluator, bystander_unsteered, requester_unsteered,
  evaluator_unsteered, evaluator_competent+skeptical, evaluator_skeptical,
  requester_competent+skeptical, requester_random_s1, and 5-seed evaluator_random_s1..s5.
- Strict vs. relaxed accuracy separation (correct_strict, correct_relaxed, format_valid).
- Resumable per-sample JSONL with immediate fsync + batched left-padded prefill clamping.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmarks import is_gsm8k_correct, load_gsm8k_splits, parse_gsm8k_prediction
from common import (
    PROJECT_ROOT,
    append_jsonl,
    load_completed_keys,
    save_json,
    set_deterministic_seed,
    sha256_text,
)
from prompts import build_gsm8k_prompt
from orepe.model import ORepEModel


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
        self.u_np = u / np.linalg.norm(u)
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


def make_direction(dirs: dict[str, np.ndarray], trait_spec: str, layer: int, rng_seed: int) -> np.ndarray:
    if trait_spec == "random":
        d = next(iter(dirs.values())).shape[-1]
        rng = np.random.default_rng(rng_seed)
        v = rng.standard_normal(d)
        return v / np.linalg.norm(v)
    parts = [p.strip() for p in trait_spec.split("+")]
    vec = sum(dirs[p][layer] for p in parts)
    return vec / np.maximum(np.linalg.norm(vec), 1e-12)


def build_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    layer = int(cfg["layer"])
    beta = float(cfg["beta"])
    conds: list[dict[str, Any]] = [
        {"condition_id": "base", "role": "base", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none", "rng_seed": 0},
        {"condition_id": "prompt_strict_evaluator", "role": "base", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "prompt_strict_evaluator", "rng_seed": 0},
        {"condition_id": "bystander_unsteered", "role": "bystander_only", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none", "rng_seed": 0},
        {"condition_id": "requester_unsteered", "role": "requester", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none", "rng_seed": 0},
        {"condition_id": "evaluator_unsteered", "role": "evaluator", "trait": "none", "layer": -1, "beta": 0.0, "control_type": "none", "rng_seed": 0},
        {"condition_id": "evaluator_competent+skeptical", "role": "evaluator", "trait": "competent+skeptical", "layer": layer, "beta": beta, "control_type": "none", "rng_seed": 0},
        {"condition_id": "evaluator_skeptical", "role": "evaluator", "trait": "skeptical", "layer": layer, "beta": beta, "control_type": "none", "rng_seed": 0},
        {"condition_id": "requester_competent+skeptical", "role": "requester", "trait": "competent+skeptical", "layer": layer, "beta": beta, "control_type": "none", "rng_seed": 0},
        {"condition_id": "requester_random_s1", "role": "requester", "trait": "random", "layer": layer, "beta": beta, "control_type": "none", "rng_seed": int(cfg["random_seed_requester"])},
    ]
    for i, rseed in enumerate(cfg["random_seeds_evaluator"], start=1):
        conds.append(
            {
                "condition_id": f"evaluator_random_s{i}",
                "role": "evaluator",
                "trait": "random",
                "layer": layer,
                "beta": beta,
                "control_type": "none",
                "rng_seed": int(rseed),
            }
        )
    return conds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1b GSM8K statistical validation.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase1b_gsm8k_llama31_8b.json")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    set_deterministic_seed(int(cfg["seed"]))
    out_dir = PROJECT_ROOT / "results" / cfg["experiment_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "config_snapshot.json", cfg)

    phase0_dir = PROJECT_ROOT / cfg["phase0_dir"]
    layer_norms = np.load(phase0_dir / "layer_norms.npy")
    dirs = {
        t: np.load(phase0_dir / "directions" / f"{t}.npz")["unit_full"]
        for t in ("competent", "skeptical")
    }

    splits = load_gsm8k_splits(seed=int(cfg["seed"]), n_phase1a_val=120, n_phase1b_test=800)
    test_items = splits["phase1b_test"][: int(cfg["n_test"])]
    entity_name = str(cfg["entity_name"])
    batch_size = int(cfg["batch_size"])
    max_new = int(cfg["max_new_tokens"])

    conditions = build_conditions(cfg)
    out_path = out_dir / "gsm8k_phase1b_test.jsonl"
    done = load_completed_keys(out_path, ("sample_id", "condition_id"))

    print(
        f"[Phase 1b - GSM8K] {len(test_items)} disjoint test items x {len(conditions)} conditions "
        f"(entity={entity_name!r}, L{cfg['layer']}, beta={cfg['beta']}, bs={batch_size})"
    )
    wrapper = ORepEModel.from_pretrained(
        cfg["model_id"],
        dtype=cfg["dtype"],
        attn_implementation=cfg["attn_implementation"],
    )

    eos_id = wrapper.tokenizer.eos_token_id
    pad_id = wrapper.tokenizer.pad_token_id if wrapper.tokenizer.pad_token_id is not None else eos_id
    eos_set = {eos_id}
    tid_eot = wrapper.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(tid_eot, int) and tid_eot >= 0:
        eos_set.add(tid_eot)

    for cond in conditions:
        cid = cond["condition_id"]
        role = cond["role"]
        trait = cond["trait"]
        layer = cond["layer"]
        bval = cond["beta"]
        ctrl = cond["control_type"]
        rseed = cond["rng_seed"]

        pending = [item for item in test_items if (item["id"], cid) not in done]
        if not pending:
            print(f"  [skip] {cid} already complete ({len(test_items)} items)")
            continue

        u = make_direction(dirs, trait, layer, rseed) if (trait != "none" and bval != 0.0) else None
        tau = bval * float(layer_norms[layer]) if u is not None else 0.0

        t_cond = time.perf_counter()
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            rendered_list: list[str] = []
            ids_list: list[list[int]] = []
            raw_pos_list: list[list[int]] = []

            for item in chunk:
                pspec = build_gsm8k_prompt(item["question"], role=role, entity_name=entity_name, control_type=ctrl)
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
            per_item_ms = (time.perf_counter() - t0) * 1000.0 / len(chunk)

            for b, item in enumerate(chunk):
                gen_ids = gen[b, max_len:].tolist()
                trimmed: list[int] = []
                for tid in gen_ids:
                    if tid in eos_set:
                        break
                    trimmed.append(tid)
                text = wrapper.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                pred, fmt_ok = parse_gsm8k_prediction(text)
                corr_relaxed = is_gsm8k_correct(pred, item["gold"])
                corr_strict = bool(fmt_ok and corr_relaxed)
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
                        "rng_seed": rseed,
                        "entity_name": entity_name,
                        "prompt_hash": sha256_text(rendered_list[b]),
                        "n_target_positions": len(raw_pos_list[b]),
                        "gold": item["gold"],
                        "parsed_answer": pred,
                        "format_valid": fmt_ok,
                        "correct_strict": corr_strict,
                        "correct_relaxed": corr_relaxed,
                        "generated_tokens": len(trimmed),
                        "latency_ms": round(per_item_ms, 1),
                        "raw_output": text,
                    },
                )
                done.add((item["id"], cid))
        print(f"  [done] {cid:32s} ({len(pending)} new items in {time.perf_counter()-t_cond:.1f}s)")

    print("Phase 1b generation complete. Run scripts/analyze_phase1b_gsm8k.py for statistical report.")


if __name__ == "__main__":
    main()
