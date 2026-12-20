# Preregistered Confirmatory Replication Protocol: `Qwen2.5-7B-Instruct`

- **Date**: 2026-12-20 (committed prior to running any Qwen2.5-7B GPU experiments)
- **Target Model**: `Qwen/Qwen2.5-7B-Instruct` (28 layers, `hidden_size=3584`, `bfloat16`)
- **Fixed Intervention Layer & Strength**: **Layer 9** ($\approx 32.1\%$ relative depth, matching Llama-3.1-8B Layer 10/32 $= 31.25\%$), **$\beta = 0.3$**
- **Tokenizer Verification**:
  - `" yes"` $\to$ `[9834]`, `" no"` $\to$ `[902]` (single tokens)
  - `" APPROVE"` $\to$ `[93654, 4491]` (`" APPRO"`), `" REJECT"` $\to$ `[3596, 7430]` (`" RE"`) (first-token discriminating)
- **Stimuli & Benchmark**: Identical 112 leak-free stories (`data/trait_stories.jsonl`) for independent Qwen direction extraction; identical 120 `SWE-bench` patches (`all_120`, with `holdout_60` / `dev_60` also reported separately), identical 4 counterbalance variants (`V1`–`V4`), identical 11 conditions (`unsteered` + `{author, evaluator}` $\times$ `{competent, incompetent, warm, cold, random}`).
- **Counterbalanced Bystander Design**: 2 symmetric counterbalance variants swapping entity names (`Alex`/`Jordan`) and bystander position (before vs. after task roles) across all 120 patches for `unsteered`, `{bystander, evaluator, author}` $\times$ `{cold, incompetent}`.
- **Statistical Inference**: Patch-clustered bootstrap ($10{,}000$ resamples at `instance_id` level), reporting both raw logit effects and standardized paired effect sizes (Cohen's $d_z = \bar{\Delta} / s_{\Delta}$ across patches) for cross-family comparability.

---

## Confirmatory Hypotheses

Let $D_t = (M_{A, t^+} - M_{A, t^-}) - (M_{E, t^+} - M_{E, t^-})$ denote the Role Difference-in-Differences (Author swing minus Evaluator swing) for trait axis $t \in \{\text{competence}, \text{warmth}\}$ on **Post-review full 4-way (`V1`–`V4`) patch averages**.

### Primary Hypothesis
- **H1**: $D_{\text{competence}} - D_{\text{warmth}} > 0$ (Competence exhibits strictly stronger Author-vs.-Evaluator role dependence than Warmth post-review).

### Secondary Hypotheses
- **H2**: $D_{\text{competence}} > 0$ (Competence Role DiD is positive).
- **H3**: For `cold`, post-review rejection shifts are strictly larger in magnitude for both Author and Evaluator than for an unrelated Bystander ($|\Delta M_{\text{author,cold}}| > |\Delta M_{\text{bystander,cold}}|$ and $|\Delta M_{\text{eval,cold}}| > |\Delta M_{\text{bystander,cold}}|$).
- **H4**: For `incompetent`, post-review rejection shifts follow the three-tier hierarchy $|\Delta M_{\text{author,incomp}}| > |\Delta M_{\text{eval,incomp}}| > |\Delta M_{\text{bystander,incomp}}|$.
- **H5**: `evaluator_cold` exhibits a negative review-stage shift relative to unsteered review generation: $(\text{PostM}_{\text{eval,cold}} - \text{PreM}_{\text{eval,cold}}) - (\text{PostM}_{\text{unsteered}} - \text{PreM}_{\text{unsteered}}) < 0$.
- **H6**: Warmth Role DiD shrinks after written review generation ($D_{\text{warmth}}^{\text{post}} - D_{\text{warmth}}^{\text{pre}} < 0$).
- **H7**: Mention-order modulation replicates: `author_second` (`V2`, `V4`) yields a larger primary 3-way interaction than `author_first` (`V1`, `V3`).

---

## Decision Criteria (Fixed Prior to Execution)

| Outcome on H1 (95% Patch-Clustered CI) | Classification |
| :--- | :--- |
| Lower bound $> 0$ | **Confirmatory replication succeeded** |
| Point estimate $> 0$, CI includes $0$ | **Directionally consistent, statistically inconclusive** |
| Upper bound $< 0$ | **Reversed effect** |
| Phase 0 fails manipulability checks | **Manipulation failure (separated from H1 falsification)** |

Any layer or strength exploration outside `(Layer 9, beta=0.3)` if H1 fails will be explicitly labeled as separate post-hoc exploratory analysis.
