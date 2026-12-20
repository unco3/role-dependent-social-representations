# Who Is Watching, Who Is Being Judged? Trait-Specific Role Dependence in LLM Social Representations

Code, stimuli, preregistration protocol, and experimental artifacts for the paper:

> **Who Is Watching, Who Is Being Judged? Trait-Specific Role Dependence in LLM Social Representations**  
> Full manuscript: [`paper/PAPER.md`](paper/PAPER.md)

## Overview

Large language models (LLMs) maintain entity-bound internal impressions of other agents (*social representations*) that causally influence downstream decisions. Building on **Object-side Representation Engineering (ORepE)** ([Wu et al., 2026](https://arxiv.org/abs/2612.27167)), this repository investigates three layers across `NousResearch/Meta-Llama-3.1-8B-Instruct` (discovery) and `Qwen/Qwen2.5-7B-Instruct` (locally preregistered confirmatory replication):

1. **Layer 1 — Representational Geometry**: Contrast-axis overlap ($\cos(v_C, v_W)$) vs. a 105-pair disjoint empirical reference distribution, 4-term cross-term decomposition, and pre-clamp projection / effective delta ($\delta = \tau - z$) audits.
2. **Layer 2 — Role-Dependent Utilization**: Full 4-way counterbalanced multi-role code auditing (`SWE-bench` 120 patches, 5,280 written reviews per model) embedding both **Author** and **Evaluator** in the identical prompt, plus unrelated **Bystander** controls and $\beta \in \{0.15, 0.30, 0.50\}$ dose-response sweeps.
3. **Layer 3 — Generation-Dependent Modulation**: Paired cross-model tests comparing pre-reasoning vs. post-review approval margins (`H5`–`H7`), alongside a controlled negative result on `GSM8K` mathematical reasoning ($n=400$, 14 conditions).

### Summary of Main Cross-Family Findings (`all_120`, 4-Way Counterbalanced)

| Hypothesis | `Llama-3.1-8B` (L10) | `Qwen2.5-7B` (L9, prereg. 16-story) | `Qwen2.5-7B` *(post-hoc 48-story)* | Cross-Family Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **H1 (Logits 3-Way: Comp $-$ Warm)** | `+6.998` $[+6.35, +7.64]$ ($d_z=+1.92$) | `+9.403` $[+7.53, +11.17]$ ($d_z=+0.92$) | `+11.213` $[+9.30, +13.10]$ ($d_z=+1.06$) | **Replicated** ($p_{\text{boot}} < 10^{-4}$) |
| **H1 (Discrete $P_{\text{approve}}$)** | `+43.8 pt` $[+38.1, +49.6]$ | `+26.9 pt` $[+17.9, +35.4]$ | `+29.2 pt` $[+20.4, +37.7]$ | **Replicated** ($p_{\text{boot}} < 10^{-4}$) |
| **H2 (Competence Role DiD)** | `+7.579` $[+7.07, +8.12]$ | `+14.412` $[+12.78, +15.97]$ | `+16.221` $[+14.48, +17.88]$ | **Replicated** ($p_{\text{boot}} < 10^{-4}$) |
| **H4 (`incompetent` A > E > Bystander)** | Replicated | Replicated | — | **Replicated** ($p_{\text{boot}} < 10^{-4}$) |
| **H5 (`evaluator_cold` review amplification)** | `-7.819` | `+0.721` | — | **Model-specific** (diff `-8.541`, $p < 10^{-4}$) |
| **H6 (Warmth Role DiD stage shift)** | `-3.269` | `+2.037` | — | **Model-specific** (diff `-5.306`, $p < 10^{-4}$) |
| **H7 (Mention-order modulation)** | `+5.927` | `-0.702` | — | **Model-specific** (diff `+6.629`, $p = 0.0002$) |

## Repository Structure

```text
.
├── paper/
│   └── PAPER.md                       # Full manuscript (v4.2)
├── PREREGISTRATION_QWEN25_7B.md       # Confirmatory protocol for Qwen2.5-7B-Instruct (H1-H7)
├── configs/                           # Experiment configurations (Phase 0, 1a, 1b, Code Auditing)
├── data/
│   ├── trait_stories.jsonl            # 112 leak-free social trait stories (7 traits x 16)
│   └── competent_expanded_48.jsonl    # 48 leak-free stories for Qwen competent robustness check
├── src/                               # Shared utilities, prompt templates, benchmark loaders
├── scripts/                           # Extraction, inference, and statistical analysis scripts
├── results/                           # Saved direction vectors, JSONL logs, and summary reports
└── requirements.txt
```

## Setup & Reproduction

### 1. Environment & Upstream Dependency

This project builds on the official **ORepE** codebase and uses its 120 `SWE-bench` code-auditing patches (`patches_120.jsonl`). Clone the upstream repository into `external/Social-Representations-ORepE`:

```bash
git clone https://github.com/unco3/role-dependent-social-representations.git
cd role-dependent-social-representations

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

mkdir -p external
git clone https://github.com/crabshellman/Social-Representations-ORepE.git external/Social-Representations-ORepE
```

### 2. Re-running Statistical Analyses (CPU Only, Using Included `results/`)

All paper tables and bootstrap confidence intervals can be reproduced directly from the included `results/` artifacts without a GPU:

```bash
python scripts/analyze_phase1b_gsm8k.py
python scripts/analyze_geometry.py
python scripts/analyze_geometry_reference.py
python scripts/analyze_cross_family.py
python scripts/analyze_behavioral_and_cross_diff.py
```

### 3. Re-running Full GPU Experiments (Tested on a Single 32GB CUDA GPU)

```bash
python scripts/build_trait_stories.py
python scripts/build_expanded_competent_stories.py

python scripts/run_phase0.py --config configs/phase0_llama31_8b.json
python scripts/run_phase0.py --config configs/phase0_qwen25_7b.json
python scripts/run_phase1b_gsm8k.py --config configs/phase1b_gsm8k_llama31_8b.json
python scripts/run_audit_role_trait.py --config configs/audit_role_trait_llama31_8b.json --steps pre_reasoning,written_review
python scripts/run_audit_role_trait.py --config configs/audit_role_trait_qwen25_7b.json --steps pre_reasoning,written_review

PYTHONPATH=. python scripts/run_controls_and_bystander.py
PYTHONPATH=. python scripts/run_qwen_bystander_and_delta.py
PYTHONPATH=. python scripts/run_revision_experiments.py
```

## Attribution & Citation

This work builds directly upon **Object-side Representation Engineering (ORepE)** and uses the ORepE steering framework and code-auditing patch dataset (`patches_120.jsonl`) introduced by Wu et al. (2026):

- **Paper**: J. Wu, W. Zhang, Y. Wang, R. Lin, G. Zhou, J. Zhang, M. Zhang, and X. Qiu (2026). *Object-side Representation Engineering: Social Representations and their Function in Large Language Models*. arXiv:2612.27167. https://arxiv.org/abs/2612.27167
- **Official Code & Benchmark Data**: https://github.com/crabshellman/Social-Representations-ORepE

```bibtex
@article{wu2026orepe,
  title   = {Object-side Representation Engineering: Social Representations and their Function in Large Language Models},
  author  = {Wu, J. and Zhang, W. and Wang, Y. and Lin, R. and Zhou, G. and Zhang, J. and Zhang, M. and Qiu, X.},
  journal = {arXiv preprint arXiv:2612.27167},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.27167}
}
```
