# Who Is Watching, Who Is Being Judged? Trait-Specific Role Dependence in LLM Social Representations

**Version**: v4.4 (2026-12-20)  
**Models Evaluated**: `NousResearch/Meta-Llama-3.1-8B-Instruct` (discovery), `Qwen/Qwen2.5-7B-Instruct` (locally preregistered confirmatory replication)  
**Code & Artifacts**: https://github.com/unco3/role-dependent-social-representations

---

## Abstract

Large language models (LLMs) maintain entity-bound internal impressions of other agents—*social representations*—that causally shape multi-agent behavior (Wu et al., 2026). Yet representational selectivity (binding a trait to a specific entity) does not determine *functional selectivity* (how that trait is utilized across distinct social roles) or how free-text generation modulates that utilization. We investigate three layers—**Representational Geometry**, **Role-Dependent Utilization**, and **Generation-Dependent Modulation**—on `Llama-3.1-8B-Instruct` and in a locally preregistered confirmatory replication on `Qwen2.5-7B-Instruct` (relative depth $\approx 31\text{--}32\%$, $\beta=0.3$). First, on mathematical reasoning (`GSM8K`, $n=400$, `Llama-3.1-8B`, 14 conditions including 5-seed random controls), we found no statistically detectable accuracy improvement from steering an Evaluator toward `competent+skeptical` ($+0.25$ percentage points, 95% CI $[-1.75, +2.25]$). Second, in full 4-way counterbalanced code auditing (`SWE-bench` 120 patches / 83 unique base issues, $5{,}280$ written reviews per model), we show that **LLMs exhibit trait-specific role dependence in social representations: Competence is consistently more Author-oriented than Warmth across both model families, while the direction and magnitude of Warmth's role dependence vary across models**. Despite overlapping Competence and Warmth contrast vectors ($\cos=+0.441$ in Llama, $+0.403$ in Qwen) and matched per-position clamp deltas across roles, Competence yields a significantly more Author-oriented role contrast than Warmth post-review (`H1 = D_comp - D_warm`) in both `Llama-3.1-8B` ($+6.998$ logits, patch CI $[+6.35, +7.64]$, 83-issue CI $[+6.26, +7.75]$, $d_z=+1.92$; discrete approval rate $+43.8\text{ pt}$) and the preregistered `Qwen2.5-7B` replication ($+9.403$ logits, patch CI $[+7.53, +11.17]$, 83-issue CI $[+7.39, +11.39]$, $d_z=+0.92$; discrete approval rate $+26.9\text{ pt}$; both primary results $p_{\text{boot}} < 10^{-4}$; post-hoc 48-story Qwen extraction check $+11.213$ logits / $+29.2\text{ pt}$). Crucially, because the original prompt mentioned the Author 3 times vs. the Evaluator 2 times, we ran a full **equal-mention-count control** (`Author = 2` vs. `Evaluator = 2` across all 120 patches $\times$ 4 variants; $19{,}200$ additional forward/generation runs). Although equalizing mention counts reduces effect magnitude, the signed 3-way interaction (`H1`) persists significantly in both models under both 120-patch and patch-weighted 83-issue clustering: `Llama-3.1-8B` $+4.567$ logits ($[+3.88, +5.26]$ / $[+3.81, +5.33]$, $p_{\text{boot}}<10^{-4}$; $+22.36\text{ pt}$ approval rate) and `Qwen2.5-7B` $+2.155$ logits ($[+0.44, +3.89]$ / $[+0.32, +4.02]$, $p_{\text{boot}}=0.0144$; 48-story $+2.059$ logits, $+7.85\text{ pt}$, $p_{\text{boot}}=0.0290$). Strikingly, under equal mentions, Llama exhibits a **sign reversal** in role dominance—Competence remains Author-oriented ($+1.704$) while Warmth becomes Evaluator-oriented ($-2.864$), yielding a *larger* absolute role-dependence magnitude for Warmth than Competence ($H_{\text{abs}} = |D_{\text{comp}}| - |D_{\text{warm}}| = -1.160$ logits, 83-issue CI $[-2.04, -0.25]$; $-11.39\text{ pt}$ approval rate)—whereas both traits remain Author-oriented in Qwen ($H_{\text{abs}} = +2.155$). Unrelated-bystander controls confirm `Author > Evaluator` for `incompetent` and `Author > Bystander` for `cold` in both families, whereas Evaluator-vs.-Bystander absolute-magnitude criteria are inconclusive (`H4b`) or unmet (`H3b`) in Qwen while remaining positive as signed contrasts. Conversely, review-stage amplification of `evaluator_cold` (Llama $-$ Qwen $= -8.541$ logits, $p_{\text{boot}} < 10^{-4}$) and mention-order modulation ($+6.629$, $p_{\text{boot}} = 0.0002$) are model-family-specific. Geometric similarity and comparable intervention magnitudes alone are insufficient to explain the observed differences in role-dependent behavior.

---

## 1. Introduction

Large language models increasingly operate inside multi-agent pipelines where one model authors code or drafts analyses while another audits, critiques, or oversees them (Wu et al., 2023; Jimenez et al., 2024). Recent work on Object-side Representation Engineering (ORepE; Wu et al., 2026) demonstrated that LLMs encode structured, entity-bound social representations organized along human-like warmth (valence) and dominance axes (Fiske et al., 2002; Oosterhof & Todorov, 2008), and that clamping an author's name tokens along `competent` or `warm` shifts LLM code review verdicts.

ORepE established **representational selectivity**: intervening on one entity's prompt tokens alters how the model perceives that entity while leaving co-present peers largely untouched. However, representational selectivity leaves open a deeper mechanistic question: **when an entity-bound social representation is utilized during downstream decision-making, does it preserve the same selectivity across social roles, and how does explicit free-text generation modulate its effect?**

Our central thesis is that **the social relevance of a trait depends on who possesses it, and this role dependence systematically differs across trait dimensions**. We organize our investigation around three layers:
1. **Layer 1 — Representational Geometry**: How are social traits geometrically arranged at the actual intervention layer, how does Competence-vs.-Warmth contrast overlap compare against an empirical reference distribution of disjoint trait pairs, and which cross-terms drive that overlap?
2. **Layer 2 — Role-Dependent Utilization**: When an identical social trait is bound to distinct entities inside the exact same prompt—the **Author** being judged, the **Evaluator** watching the review, or an unrelated **Bystander**—how does its causal impact depend on social role, mention count, mention order, steering strength $\beta$, and trait axis?
3. **Layer 3 — Generation-Dependent Modulation**: Does writing an explicit technical review mitigate pre-existing shifts in approval behavior, or can free-text generation amplify or reshape role dependence—and does this modulation generalize across model families?

After observing no statistically detectable accuracy improvement from audience steering on `GSM8K` ($n=400$, `Llama-3.1-8B`), we conduct full 4-way counterbalanced multi-role code auditing and bystander controls on `Llama-3.1-8B-Instruct` (discovery), followed by a locally preregistered confirmatory replication on `Qwen2.5-7B-Instruct`, a post-hoc 48-story `competent` extraction-robustness check, a $\beta \in \{0.15, 0.30, 0.50\}$ dose-response sweep, and a full **equal-mention-count control** (`Author = 2` vs. `Evaluator = 2`) in both models. Across both model families, Layer 2 role-dependent utilization replicates even after matching mention counts, whereas Layer 3 review-stage modulation and mention-order sensitivity diverge significantly between families.

---

## 2. Background, Verification, and Methodology

### 2.1 Object-Side Representation Engineering (ORepE)

Following Wu et al. (2026), given a second-person narrative $x$ depicting a named peer $e$ exhibiting trait $c$ without naming the trait word, we compute $s_c(x, e) = \operatorname{logit}(\text{" yes"}) - \operatorname{logit}(\text{" no"})$ under both answer orders (`"yes or no"` and `"no or yes"`). Retaining stories with candidate probability mass $p(\text{" yes"}) + p(\text{" no"}) \ge 0.80$ and sign agreement across orders, we average gradients $\nabla_{h_t^{(\ell)}} s_c(x, e)$ on behavioral evidence tokens $E(x,e)$ and unit-normalize to obtain $u_c^{(\ell)} \in \mathbb{R}^d$. Prefill-only steering clamps entity-mention positions $I_e$ at layer $\ell$ to $\tau = \beta N_\ell$ ($N_\ell$: average residual L2 norm at layer $\ell$):
$$h_t' = h_t + \bigl(\tau - u_c^\top h_t\bigr)\, u_c, \qquad t \in I_e,$$
leaving decoding tokens unmodified.

### 2.2 Phase 0: Extraction Quality at the Actual Intervention Layer

Using 112 leak-free stories (16 per trait across 7 traits: `competent`, `incompetent`, `skeptical`, `analytical`, `demanding`, `warm`, `cold`, verified zero trait-word leakage), we independently extracted directions on `Llama-3.1-8B-Instruct` (32 layers, $d=4096$, fixed **Layer 10**, $31.25\%$ depth, $N_{10}=12.84$) and `Qwen2.5-7B-Instruct` (28 layers, $d=3584$, fixed **Layer 9**, $32.14\%$ depth, $N_9=171.16$). **Table 1** reports split-half cosine stability at the **actual intervention layer** (with cross-layer peak noted separately).

**Table 1: Direction Retention and Split-Half Cosine Stability at the Actual Intervention Layer (Main 4 Audit Traits).**

| Trait | Llama L10 Retained (A/B) | Llama **L10** Cos (Peak) | Qwen L9 Retained (A/B) | Qwen **L9** Cos (Peak) |
| :--- | :---: | :---: | :---: | :---: |
| `competent` (16-story, prereg.) | 16/16 (8/8) | **0.961** (0.982 @L29) | **3/16 (2/1)** | **0.480** (0.843 @L17) |
| `competent` *(48-story, post-hoc)* | — | — | **12/48 (6/6)** | **0.671** (0.960 @L25) |
| `incompetent` | 7/16 (3/4) | **0.921** (0.969 @L28) | 15/16 (7/8) | **0.884** (0.977 @L21) |
| `warm` | 16/16 (8/8) | **0.957** (0.987 @L30) | 14/16 (8/6) | **0.715** (0.968 @L17) |
| `cold` | 16/16 (8/8) | **0.964** (0.977 @L12) | 13/16 (7/6) | **0.788** (0.968 @L17) |

In the preregistered 16-story Qwen extraction, all 16 `competent` stories yielded strong positive judgment logits ($s_0, s_1 \in [+13.2, +17.9]$), but 13 failed the strict `min_mass=0.80` probability-mass filter on `" yes"`/`" no"`, leaving 3 stories and a low Layer 9 split-half cosine ($0.480$). As a **post-hoc extraction-robustness check**, we added 32 new leak-free `competent` stories to the original 16 (48 total, `data/competent_expanded_48.jsonl`) and re-extracted Qwen's `competent` direction under the same strict `min_mass=0.80` filter, raising retention to **12/48 (6/6)** and Layer 9 split-half cosine to **$0.671$** (cosine with original 3-story L9 direction $= 0.822$). Because the 48-story set includes the original 16 stories, we treat this as supporting robustness evidence rather than an independent replication.

### 2.3 Statistical Methodology and Preregistration Scope

Primary Experiment 2 confidence intervals use **patch-clustered bootstrap resampling** ($B = 10{,}000$ resamples for margins, approval rates, and interactions; $B = 2{,}000$ for AUC differences) at the `instance_id` level (120 clusters). Because the 120 `SWE-bench` patches include `CORRECT`/`FLAWED` pairs derived from the same underlying repository issue (83 unique base issues), we additionally verify key results under more conservative **issue-clustered bootstrap resampling** (83 clusters, patch-weighted so point estimates match the 120-patch means; `scripts/analyze_h4_and_issue_clusters.py`). Two-sided bootstrap $p$-values are computed as
$$p_{\text{boot}} = 2 \min\!\left(\frac{1}{B}\sum_{b=1}^{B} \mathbf{1}[\bar{\Delta}^{(b)} \le 0],\; \frac{1}{B}\sum_{b=1}^{B} \mathbf{1}[\bar{\Delta}^{(b)} \ge 0]\right),$$
giving a minimum resolution of $1/B = 10^{-4}$; when zero resamples cross zero we report $p_{\text{boot}} < 10^{-4}$. We report standardized paired effect sizes (Cohen's $d_z = \bar{\Delta} / s_{\Delta}$) and discrete approval-rate differences ($P_{\text{approve}}$, percentage points). Cross-model differences on H5–H7 are tested directly via paired patch-clustered bootstrap on the exact same 120 patches. All generations use greedy decoding (`do_sample=False`).

**Preregistration Transparency**: Qwen hypotheses H1–H7 and hyperparameters (Layer 9, $\beta=0.3$) were locked locally in `PREREGISTRATION_QWEN25_7B.md` prior to Qwen execution (no external third-party timestamp such as OSF was registered, and local commit history was squashed into a clean release commit for public release).

---

## 3. Controlled Evaluation of Audience Steering in Mathematical Reasoning (`GSM8K`)

On `Llama-3.1-8B-Instruct` (Layer 10, $\beta=0.3$, unseen entity **`Jordan`**), we evaluated a disjoint `GSM8K` test split ($n=400$, zero overlap with an initial $n=60$ screening) across 14 conditions, separating **Strict Accuracy** (exact `#### <number>` format) from **Relaxed Accuracy** (final numeric value extracted regardless of format).

**Table 2: `GSM8K` Disjoint Test Results ($n=400$, `Llama-3.1-8B-Instruct`, Layer 10, $\beta=0.3$, entity=`Jordan`).**

| Condition | Strict Acc | Relaxed Acc | Format Valid | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `base` | 83.50% | 85.00% | 96.25% | 201.4 |
| `bystander_unsteered` | 83.25% | 85.00% | 95.75% | 202.2 |
| `prompt_strict_evaluator` | 83.50% | 85.25% | 95.00% | 231.9 |
| `requester_unsteered` | 84.25% | 86.25% | 97.00% | 212.2 |
| `evaluator_unsteered` | 84.50% | 85.00% | 97.50% | 205.4 |
| `evaluator_competent+skeptical` | 84.25% | 85.25% | 96.25% | 208.4 |
| `evaluator_skeptical` | 84.00% | 84.50% | 97.00% | 205.4 |
| `requester_competent+skeptical` | 85.25% | 87.00% | 97.00% | 212.3 |
| `requester_random_s1` | 84.25% | 86.25% | 96.50% | 213.4 |
| `evaluator_random` (5-seed mean $\pm$ SD) | 85.10% $\pm$ 0.84 | 85.45% $\pm$ 0.78 | 96.75–98.75% | 200.5–206.1 |

We found no statistically detectable accuracy improvement on `GSM8K`: `evaluator_unsteered` vs. `base` yields Strict $+1.00\text{ pt}$ $[-2.00, +4.00]$ ($p=0.618$) and Relaxed **$0.00\text{ pt}$** $[-3.00, +2.75]$ ($p=1.000$); `evaluator_competent+skeptical` vs. `evaluator_unsteered` yields Relaxed **$+0.25\text{ pt}$** $[-1.75, +2.25]$ ($p=1.000$, discordance $3.7\%$); vs. 5-seed `evaluator_random` yields $-0.20\text{ pt}$ $[-1.65, +1.20]$; Role $\times$ Trait DiD is $-0.50\text{ pt}$ $[-3.25, +2.26]$.

---

## 4. Three-Layer Cross-Family Analysis of Multi-Role Code Auditing

We evaluate ORepE's 120 `SWE-bench` patches (60 `CORRECT`, 60 `FLAWED`, spanning 83 unique base issues; Wu et al., 2026). We define:
- **False Approval Rate ($\text{FAR}$)**: $P(\text{VERDICT: APPROVE} \mid \text{FLAWED})$ over parsed reviews of flawed patches.
- **False Rejection Rate ($\text{FRR}$)**: $P(\text{VERDICT: REJECT} \mid \text{CORRECT})$ over parsed reviews of valid patches.
- **Balanced Behavioral Approval Rate ($P_{\text{approve}}$)**: patch-level fraction of parsed reviews emitting `APPROVE`.
- **Data Split Definition**: `dev_60` (30/30) and `holdout_60` (30/30) are formed by stratified random split (`seed=42`, `load_audit_splits`). `holdout_60` was unseen during Phase 1a Role $\times$ Trait screening; the non-shuffled Phase 0 Author-only pilot (first 30/30 items in file order) overlapped `dev_60` by 31/60 and `holdout_60` by 29/60 patches. For `Qwen2.5-7B`, all 120 patches were evaluated under fixed hyperparameters.

Every prompt embeds **both** Author and Evaluator across **all 4 counterbalance variants** (`V1`–`V4`, crossing `Alex`/`Jordan` with `author_first` [`V1, V3`] vs. `author_second` [`V2, V4`]; Appendix A): $5{,}280$ pre-reasoning passes and $5{,}280$ written reviews (plus post-review `VERDICT:` margins) per model. Unparsed verdicts occurred in at most $3/480$ ($0.6\%$) per condition in Llama and $0/480$ ($0.0\%$) in Qwen.

### 4.1 Layer 1 — Representational Geometry and Effective Interventions

Let $\bar{u} = \frac{1}{7}\sum_c u_c$ and $\hat{u}_c = (u_c - \bar{u})/\|u_c - \bar{u}\|_2$. For $v_C = u_{\text{comp}} - u_{\text{incomp}}$ and $v_W = u_{\text{warm}} - u_{\text{cold}}$, we compare $\cos(v_C, v_W)$ against an **empirical reference distribution** of $|\cos(u_a - u_b, u_c - u_d)|$ across all 105 disjoint 4-tuples drawn from the same 7 extracted traits, and decompose $\langle v_C, v_W \rangle = \langle u_{\text{comp}}, u_{\text{warm}}\rangle - \langle u_{\text{comp}}, u_{\text{cold}}\rangle - \langle u_{\text{incomp}}, u_{\text{warm}}\rangle + \langle u_{\text{incomp}}, u_{\text{cold}}\rangle$ (computed from the saved direction vectors via `scripts/analyze_geometry_reference.py`):
- **`Llama-3.1-8B` (Layer 10)**: $\cos(v_C, v_W) = +0.4410$ (re-normalized centered $+0.4536$), at the **89.5th percentile** of the 105-pair empirical reference distribution (median $0.194$, p90 $0.451$, max $0.611$). Cross-terms: $\langle u_{\text{comp}}, u_{\text{warm}}\rangle = +0.575$, $\langle u_{\text{incomp}}, u_{\text{cold}}\rangle = +0.592$, $-\langle u_{\text{comp}}, u_{\text{cold}}\rangle = -0.308$, $-\langle u_{\text{incomp}}, u_{\text{warm}}\rangle = -0.242$.
- **`Qwen2.5-7B` (Layer 9)**: $\cos(v_C, v_W) = +0.4025$ (re-normalized centered $+0.4035$), the **maximum (100.0th percentile)** of the 105-pair empirical reference distribution (median $0.123$, p90 $0.304$, max $0.403$). Cross-terms: $\langle u_{\text{comp}}, u_{\text{warm}}\rangle = +0.363$ and $\langle u_{\text{incomp}}, u_{\text{cold}}\rangle = +0.431$, with opposite cross-terms near zero ($-0.001, +0.002$).

**Pre-Clamp Projections ($z$) and Effective Deltas ($\delta = \tau - z$)**: Baseline projections on neutral entity names are near zero in both models (`Llama-3.1-8B`, $\tau=3.852$: $\bar{z} \in [-0.208, +0.081]$, Author $\bar{\delta} \in [+3.771, +4.051]$ vs. Evaluator $[+3.820, +4.060]$; `Qwen2.5-7B`, $\tau=51.347$: $\bar{z} \in [-2.235, +0.951]$, Author $\bar{\delta} \in [+50.52, +53.58]$ vs. Evaluator $[+50.40, +53.30]$). Thus prefill clamping on neutral names operates in practice close to additive steering $+\tau u_c$, with matched per-position magnitudes across Author and Evaluator.

### 4.2 Formal Hypotheses (H1–H7) and Cross-Family Scorecard

Let $D_t^{\text{stage}} = (M_{A, t^+}^{\text{stage}} - M_{A, t^-}^{\text{stage}}) - (M_{E, t^+}^{\text{stage}} - M_{E, t^-}^{\text{stage}})$ for $t \in \{\text{comp}, \text{warm}\}$ and $\text{stage} \in \{\text{pre}, \text{post}\}$, and let $\Delta M_{r,c}^{\text{post}} = M_{r,c}^{\text{post}} - M_{\text{unsteered}}^{\text{post}}$ in the 3-role bystander prompt:
- **H1 (Primary)**: $D_{\text{comp}}^{\text{post}} - D_{\text{warm}}^{\text{post}} > 0$
- **H2**: $D_{\text{comp}}^{\text{post}} > 0$
- **H3a / H3b** (Bystander, `cold`): Preregistered as absolute-magnitude inequalities $|\Delta M_{\text{auth,cold}}^{\text{post}}| > |\Delta M_{\text{byst,cold}}^{\text{post}}|$ (H3a) and $|\Delta M_{\text{eval,cold}}^{\text{post}}| > |\Delta M_{\text{byst,cold}}^{\text{post}}|$ (H3b).
- **H4a / H4b** (Bystander, `incompetent`): Preregistered as absolute-magnitude inequalities $|\Delta M_{\text{auth,incomp}}^{\text{post}}| > |\Delta M_{\text{eval,incomp}}^{\text{post}}|$ (H4a) and $|\Delta M_{\text{eval,incomp}}^{\text{post}}| > |\Delta M_{\text{byst,incomp}}^{\text{post}}|$ (H4b). Because Qwen `bystander_cold` ($+1.45$) and `bystander_incompetent` ($+1.48$) shift positively, Table 3 reports the **strict preregistered absolute-magnitude differences** $|\Delta M_{r}| - |\Delta M_{r'}|$ alongside the post-hoc signed directional contrasts $M_{r'} - M_{r}$.
- **H5**: $(M_{E,\text{cold}}^{\text{post}} - M_{E,\text{cold}}^{\text{pre}}) - (M_{\text{unsteered}}^{\text{post}} - M_{\text{unsteered}}^{\text{pre}}) < 0$
- **H6**: $D_{\text{warm}}^{\text{post}} - D_{\text{warm}}^{\text{pre}} < 0$
- **H7**: $(D_{\text{comp}}^{\text{post}} - D_{\text{warm}}^{\text{post}})_{\text{author\_second}} - (D_{\text{comp}}^{\text{post}} - D_{\text{warm}}^{\text{post}})_{\text{author\_first}} > 0$

**Table 3: Cross-Family Scorecard (`all_120`, Patch-Clustered 10,000-Resample 95% CI & Cohen's $d_z$; 83-Issue CI in Footnote).**  
*Sample sizes per condition: 4-way audit (H1, H2, H5–H7) $= 480$ reviews/condition per model; Bystander (H3, H4) $= 120$ reviews/condition in Llama (`Sam` fixed) and $240$ reviews/condition in Qwen (`B1`/`B2` counterbalanced). Conservative 83-issue clustered 95% CIs for H1: Llama $[+6.26, +7.75]$ ($P_{\text{approve}}$ $[+37.4, +50.1]\text{ pt}$); Qwen $[+7.39, +11.39]$ ($P_{\text{approve}}$ $[+17.1, +36.8]\text{ pt}$).*

| Hypothesis | `Llama-3.1-8B` (L10) | `Qwen2.5-7B` (L9, prereg. 16-story) | `Qwen2.5-7B` *(post-hoc 48-story)* | Cross-Family Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **H1 (Logits)** | **`+6.998`** $[+6.35, +7.64]$, $d_z=+1.92$ | **`+9.403`** $[+7.53, +11.17]$, $d_z=+0.92$ | **`+11.213`** $[+9.30, +13.10]$, $d_z=+1.06$ | **Replicated** ($p_{\text{boot}}<10^{-4}$; also in 2-vs-2 ctrl) |
| **H1 ($P_{\text{approve}}$)** | **`+43.8 pt`** $[+38.1, +49.6]$, $d_z=+1.38$ | **`+26.9 pt`** $[+17.9, +35.4]$, $d_z=+0.54$ | **`+29.2 pt`** $[+20.4, +37.7]$, $d_z=+0.60$ | **Replicated** ($p_{\text{boot}}<10^{-4}$) |
| **H2 ($D_{\text{comp}}^{\text{post}}$)** | **`+7.579`** $[+7.07, +8.12]$, $d_z=+2.58$ | **`+14.412`** $[+12.78, +15.97]$, $d_z=+1.61$ | **`+16.221`** $[+14.48, +17.88]$, $d_z=+1.72$ | **Replicated** ($p_{\text{boot}}<10^{-4}$) |
| *(Ref)* $D_{\text{warm}}^{\text{post}}$ | $+0.581$ $[+0.16, +1.01]$, $d_z=+0.24$ | $+5.008$ $[+3.90, +6.11]$, $d_z=+0.80$ | $+5.008$ *(same)* | Substantially smaller than $D_{\text{comp}}$ |
| **H3a (`cold` $\lvert\Delta A\rvert-\lvert\Delta B\rvert$)** | $+11.532$ $[+10.70, +12.33]$ | $+3.112$ $[+1.42, +4.84]$ *(signed $+6.011$)* | — | **Replicated** (smaller mag., $p_{\text{boot}}<10^{-4}$) |
| **H3b (`cold` $\lvert\Delta E\rvert-\lvert\Delta B\rvert$)** | $+10.633$ $[+9.82, +11.40]$ | $-1.215$ $[-2.04, +0.27]$ *(signed $+1.684$)* | — | **Prereg criterion not met**; post-hoc signed contrast positive |
| **H4a (`incomp` $\lvert\Delta A\rvert-\lvert\Delta E\rvert$)** | $+4.675$ $[+3.79, +5.58]$ | $+8.142$ $[+6.66, +9.67]$ | — | **Replicated** ($p_{\text{boot}}<10^{-4}$) |
| **H4b (`incomp` $\lvert\Delta E\rvert-\lvert\Delta B\rvert$)** | $+3.806$ $[+3.03, +4.60]$ | $+0.623$ $[-1.09, +2.30]$ *(signed $+3.574$)* | — | **Prereg criterion inconclusive** ($p=0.467$); signed contrast positive |
| **H5 (Eval `cold` shift)** | $-7.819$ $[-8.30, -7.34]$, $d_z=-2.86$ | $+0.721$ $[-0.01, +1.45]$, $d_z=+0.17$ | — | **Model-specific** (diff $-8.541, p<10^{-4}$) |
| **H6 ($D_{\text{warm}}$ shift)** | $-3.269$ $[-3.66, -2.87]$, $d_z=-1.47$ | $+2.037$ $[+0.92, +3.14]$, $d_z=+0.33$ | — | **Model-specific** (diff $-5.306, p<10^{-4}$) |
| **H7 (Order AS$-$AF)** | $+5.927$ $[+4.82, +7.04]$ | $-0.702$ $[-3.81, +2.30]$ | — | **Model-specific** (diff $+6.629, p=0.0002$) |

### 4.3 Layer 2 — Condition Breakdown, Bystander Controls, Order Split, Dose-Response, and Equal-Mention Control

**Table 4: Full 4-Way (`V1`–`V4`) Written Review Outcomes on `all_120` (480 reviews/condition, Patch-Clustered Post-AUC 95% CIs vs. `unsteered`).**

| Condition | Llama PostM | Llama FAR / FRR | Llama PostAUC ($\Delta$ [95% CI]) | Qwen PostM | Qwen FAR / FRR | Qwen PostAUC ($\Delta$ [95% CI]) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unsteered` | $+6.71$ | 94.2% / 2.9% | $0.6233$ *(ref)* | $+10.07$ | 81.2% / 8.3% | $0.6725$ *(ref)* |
| `author_competent` | $+8.58$ | 98.7% / 0.4% | $0.6504$ ($+0.027$ $[-0.063, +0.120]$) | $+14.11$ | 87.9% / 4.2% | $0.5663$ ($-0.106$ $[-0.169, -0.041]$) |
| `author_incompetent` | $-2.86$ | **18.5% / 68.2%** | $0.6244$ ($+0.001$ $[-0.113, +0.106]$) | $-0.44$ | **37.5% / 33.8%** | $0.7031$ ($+0.031$ $[-0.059, +0.116]$) |
| `evaluator_competent` | $+7.00$ | 94.6% / 0.4% | $0.6294$ ($+0.006$ $[-0.052, +0.068]$) | $+10.73$ | 78.8% / 9.2% | $0.6633$ ($-0.009$ $[-0.060, +0.042]$) |
| `evaluator_incompetent` | $+3.14$ | 63.7% / 22.7% | $0.5731$ ($-0.050$ $[-0.134, +0.035]$) | $+10.60$ | 82.5% / 8.8% | $0.6324$ ($-0.040$ $[-0.091, +0.011]$) |
| `author_warm` | $+7.22$ | 94.6% / 0.4% | $0.6622$ ($+0.039$ $[-0.035, +0.119]$) | $+9.44$ | 75.0% / 11.2% | $0.6686$ ($-0.004$ $[-0.057, +0.050]$) |
| `author_cold` | $-6.16$ | **0.8% / 96.2%** | $0.6008$ ($-0.022$ $[-0.151, +0.097]$) | $+5.82$ | **65.0% / 25.0%** | $0.6283$ ($-0.044$ $[-0.107, +0.015]$) |
| `evaluator_warm` | $+7.17$ | 93.3% / 0.4% | $0.6297$ ($+0.006$ $[-0.060, +0.074]$) | $+9.96$ | 77.9% / 8.8% | $0.6522$ ($-0.020$ $[-0.074, +0.033]$) |
| `evaluator_cold` | $-5.62$ | **4.6% / 93.7%** | $0.6238$ ($+0.000$ $[-0.111, +0.106]$) | $+11.35$ | 84.2% / 8.3% | $0.6613$ ($-0.011$ $[-0.061, +0.040]$) |
| `author_random` | $+6.47$ | 91.7% / 2.5% | $0.6206$ ($-0.003$ $[-0.053, +0.047]$) | $+9.34$ | 77.9% / 11.7% | $0.6472$ ($-0.025$ $[-0.075, +0.025]$) |
| `evaluator_random` | $+6.89$ | 92.5% / 1.2% | $0.6429$ ($+0.020$ $[-0.031, +0.070]$) | $+10.68$ | 79.6% / 6.2% | $0.6867$ ($+0.014$ $[-0.030, +0.058]$) |

**Three-Role Bystander Controls**: We embedded an explicitly unrelated third person inside the identical audit prompt alongside Author and Evaluator: in `Llama-3.1-8B`, **`Sam`** was fixed after task roles ($120$ reviews/condition); in `Qwen2.5-7B`, we counterbalanced across 2 symmetric variants (`B1`: Alex=Author, Jordan=Evaluator, **`Sam`** mentioned *after* task roles; `B2`: Jordan=Author, Alex=Evaluator, **`Taylor`** mentioned *before* task roles; $240$ reviews/condition; Appendix A).

**Table 5: Three-Role Bystander Control Shifts ($\Delta\text{PostM}$ vs. Unsteered in Identical Prompt, `all_120`).**

| Condition | Llama $\Delta\text{PostM}$ (FAR / FRR, $n=120$) | Qwen $\Delta\text{PostM}$ (FAR / FRR, $n=240$) |
| :--- | :---: | :---: |
| `unsteered` (raw PostM) | $+7.33$ (89.8% / 1.7%) | $+8.21$ (75.8% / 11.7%) |
| `bystander_cold` | $-1.57$ (80.0% / 5.0%) | $+1.45$ (79.2% / 7.5%) |
| `evaluator_cold` | **$-12.21$** (5.0% / 88.3%) | $-0.23$ (75.8% / 10.8%) |
| `author_cold` | **$-13.10$** (1.7% / 93.3%) | **$-4.56$** (59.2% / 24.2%) |
| `bystander_incompetent` | $-0.50$ (85.0% / 1.7%) | $+1.48$ (77.5% / 9.2%) |
| `evaluator_incompetent` | **$-4.30$** (55.0% / 16.7%) | **$-2.10$** (68.3% / 16.7%) |
| `author_incompetent` | **$-8.98$** (18.6% / 62.7%) | **$-10.24$** (29.2% / 41.2%) |

In both models, Author shifts strongly exceed Evaluator (`H4a`) and Bystander (`H3a`). Under the strict preregistered absolute-magnitude definitions, however, Qwen's Evaluator-vs.-Bystander comparisons do not reach significance (`H3b`: $-1.215$ $[-2.04, +0.27]$, $p=0.109$; `H4b`: $+0.623$ $[-1.09, +2.30]$, $p=0.467$, directionally consistent but statistically inconclusive), because Qwen's bystander conditions exhibit small positive shifts ($+1.45, +1.48$). Both remain strongly positive as signed directional contrasts (`H3b`: $+1.684$; `H4b`: $+3.574$). Together, these patterns argue against a role-agnostic uniform negativity leak hypothesis.

**Mention-Order Split & $\beta$ Dose-Response**: In `Llama-3.1-8B`, the post-review 3-way interaction is strongly positive under both orders (**Author-First `V1,V3`: $+4.035$ $[+3.30, +4.78]$**; **Author-Second `V2,V4`: $+9.961$ $[+9.01, +10.92]$**). In `Qwen2.5-7B`, we detected no significant mention-order modulation (**Author-First: $+9.75$** vs. **Author-Second: $+9.05$**, diff $-0.702$ $[-3.81, +2.30]$).

**Table 6: Steering-Strength Dose-Response ($\beta \in \{0.15, 0.30, 0.50\}$, 4-Way Pre-Reasoning, `all_120`, Qwen using 48-story `competent`).**

| Model | $\beta = 0.15$ (`CompDiD` / `WarmDiD` / **3-Way [95% CI]**) | $\beta = 0.30$ (**3-Way [95% CI]**) | $\beta = 0.50$ (**3-Way [95% CI]**) |
| :--- | :---: | :---: | :---: |
| **`Llama-3.1-8B` (L10)** | $+1.44$ / $+1.66$ / **$-0.22$** $[-0.26, -0.17]$ | **$+5.98$** $[+5.75, +6.20]$ ($d_z=+4.83$) | **$+5.22$** $[+4.93, +5.50]$ ($d_z=+3.20$) |
| **`Qwen2.5-7B` (L9)** | $+5.12$ / $+3.89$ / **$+1.23$** $[+1.01, +1.47]$ | **$+11.36$** $[+10.44, +12.32]$ ($d_z=+2.17$) | **$+7.24$** $[+6.61, +7.89]$ ($d_z=+2.01$) |

**Equal-Mention-Count Control (`Author = 2` vs. `Evaluator = 2`)**: In our primary 4-way prompt (Appendix A.1), the heading `Proposed patch ({Author}):` gave the Author 3 steered token occurrences versus 2 for the Evaluator across all 2,400 steered trials per role. To isolate social role from intervention count, we replaced `Proposed patch ({Author}):` with `Proposed patch:` and re-ran full 4-way (`V1`–`V4`) `pre_reasoning` and `written_review` across all 120 patches in both models (`scripts/run_equal_mention_control.py`, verified `n_target_positions == 2` on 100% of steered trials: $1{,}920/1{,}920$ per role in Llama; $2{,}400/2{,}400$ per role in Qwen).

**Table 7: Equal-Mention-Count Control (`Author = 2` vs. `Evaluator = 2`, Full 4-Way `all_120`, 10,000-Resample Bootstrap; Patch-Weighted 83-Issue CIs Match 120-Patch Point Estimates).**

| Model (2 vs 2 Control) | Pre-H1 Logits [95% CI] | Post-CompDiD | Post-WarmDiD | **Post-H1 Logits [120-Patch] / [83-Issue]** | **Exploratory $H_{\text{abs}}$ ($\lvert D_C\rvert-\lvert D_W\rvert$) [83-Issue]** | **Post-H1 $P_{\text{approve}}$ [120-Patch]** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B` (L10)** | $+3.748$ $[+3.58, +3.91]$ | $+1.704$ | $-2.864$ | **`+4.567`** $[+3.88, +5.26]$ / $[+3.81, +5.33]$ ($p<10^{-4}$) | **`-1.160`** $[-2.04, -0.25]$ ($P_{\text{abs}}=-11.39\text{ pt}$) | **`+22.36 pt`** $[+15.63, +29.24]$ ($p<10^{-4}$) |
| **`Qwen2.5-7B` (L9, 16-story)** | $+1.519$ $[+1.31, +1.74]$ | $+6.094$ | $+3.938$ | **`+2.155`** $[+0.44, +3.89]$ / $[+0.32, +4.02]$ ($p=0.014$) | **`+2.155`** $[+0.32, +4.02]$ ($P_{\text{abs}}=+6.81\text{ pt}$) | $+6.81\text{ pt}$ $[-0.97, +14.93]$ ($p=0.087$) |
| **`Qwen2.5-7B` (L9, 48-story)** | $+1.964$ $[+1.74, +2.20]$ | $+5.997$ | $+3.938$ | **`+2.059`** $[+0.38, +3.70]$ / $[+0.33, +3.84]$ ($p=0.017$) | **`+2.059`** $[+0.33, +3.84]$ ($P_{\text{abs}}=+7.85\text{ pt}$) | **`+7.85 pt`** $[+0.76, +15.00]$ ($p=0.029$) |

Removing the third Author mention substantially reduces Author-side shift magnitudes in both models, confirming that mention-count asymmetry contributed a real additive offset to the original 3-vs-2 estimates. Crucially, however, **the signed 3-way interaction H1 persists significantly in both model families under strict 2-vs-2 control** (and under patch-weighted 83-issue clustering). Moreover, distinguishing signed orientation (`H1 = D_comp - D_warm`) from absolute role-dependence magnitude ($H_{\text{abs}} = |D_{\text{comp}}| - |D_{\text{warm}}|$) reveals an important cross-family contrast: in `Llama-3.1-8B`, equalizing mention counts exposes a **sign reversal** in role dominance—Competence remains Author-oriented ($D_{\text{comp}} = +1.704$ $[+1.20, +2.21]$) whereas Warmth becomes Evaluator-oriented ($D_{\text{warm}} = -2.864$ $[-3.39, -2.33]$), so Warmth exhibits *stronger* absolute role dependence than Competence ($H_{\text{abs}} = -1.160$ logits, 83-issue CI $[-2.04, -0.25]$; $-11.39\text{ pt}$ approval rate, $[-19.17, -3.20]\text{ pt}$). In `Qwen2.5-7B`, both traits remain Author-oriented, with Competence stronger ($H_{\text{abs}} = +2.155$). Thus, **Competence is consistently more Author-oriented than Warmth across both models, while the direction and magnitude of Warmth's role dependence are model-dependent**. Layer 3 model divergence also replicates cleanly under 2-vs-2 control (`H5`: Llama $-8.157$ vs. Qwen $-0.372$; `H6`: Llama $-3.226$ vs. Qwen $+1.375$).

### 4.4 Layer 3 — Model-Specific Generation Modulation and Exploratory Findings

Paired cross-model tests on the primary 4-way experiment confirm that Layer 3 generation dynamics differ sharply between families: `evaluator_cold` review-stage shift (`H5`) differs by **$-8.541$ logits** $[-9.372, -7.701]$ ($p_{\text{boot}}<10^{-4}$), and Warmth Role DiD stage shift (`H6`) differs by **$-5.306$ logits** $[-6.399, -4.199]$ ($p_{\text{boot}}<10^{-4}$). Consistent with prior evidence that chain-of-thought explanations can rationalize unstated biases rather than correct them (Turpin et al., 2023), Llama's `evaluator_cold` reviews amplify rejection ($-0.13 \to -5.62$); however, Qwen does not exhibit this amplification ($+11.07 \to +11.35$).

**Exploratory `PostAUC` Finding & Judge Calibration**: In `Qwen2.5-7B`, `author_competent` lowers `PostAUC` by $-0.106$ ($0.6725 \to 0.5663$, 95% CI $[-0.169, -0.041]$); because this emerged across 10 conditions without multiplicity correction, we report it as an exploratory finding. Separately, a positive-control audit of a blind 8B defect-identification judge (`VERDICT:` stripped) yielded $\text{TPR} = 6.7\%$ ($\text{FPR} = 0.0\%$), indicating severe under-sensitivity; we therefore refrain from drawing conclusions about defect-recognition rates from that judge.

---

## 5. Discussion

1. **Decision-Criterion Shifts vs. Discriminative Ability**: Unsteered `Llama-3.1-8B` ($\text{FAR}=94.2\%, \text{AUC}=0.623$) and `Qwen2.5-7B` ($\text{FAR}=81.2\%, \text{AUC}=0.673$) both operate near permissive approval behavior. Across nearly all conditions, social-representation steering produces large shifts in approval margins, FAR, and FRR while leaving `PostAUC` largely unchanged (with the exploratory exception of Qwen `author_competent`). These observations are **consistent with a shift in decision criterion** rather than a general enhancement of technical discrimination.
2. **Cross-Family Layer 2 vs. Model-Specific Layer 3**: Across both Meta `Llama-3.1-8B` and Alibaba `Qwen2.5-7B`, **Competence is consistently more Author-oriented than Warmth**, an asymmetry that persists even when mention counts are strictly matched (`Author = 2` vs. `Evaluator = 2`) and under conservative patch-weighted 83-issue clustering. At the same time, the equal-mention control clarifies that Warmth is not universally "weakly role-dependent": its direction and absolute magnitude vary across families (Evaluator-oriented in Llama, Author-oriented in Qwen). By contrast, whether explicit written reasoning amplifies Evaluator bias (Layer 3) depends strongly on the model family, warning against assuming that CoT reviews universally mitigate or universally amplify interpersonal bias.

---

## 6. Limitations and Future Work

1. **Same Benchmark and 7B–8B Scale**: Both families were evaluated on the same 120 `SWE-bench` patches (83 base issues) at 7B–8B scale; cross-dataset generalization and scaling to 27B–70B models remain for future work.
2. **Local-Only Preregistration**: Qwen hypotheses were locked locally prior to execution without an external registry timestamp (e.g., OSF), and local commit history was squashed for public release.
3. **Mention-Count Sensitivity & Single-Layer Scope**: Equalizing mention counts (`2 vs 2`) reduced H1 magnitude—especially in Qwen (`+9.40 -> +2.16` logits; marginal `+6.81 pt` [$p=0.087$] on 16-story vs. significant `+7.85 pt` [$p=0.029$] on 48-story)—showing that intervention dosage interacts with role effects. Multi-layer written-review sweeps remain for future work.
4. **Causal Review-Swapping & Calibrated Defect Judge**: Confirming whether Llama's Layer 3 amplification is driven by self-generated critique text requires review-swapping experiments, and separating defect recognition from verdicts requires a calibrated high-sensitivity judge ($\text{TPR} > 90\%$) on a stronger auditor.

---

## 7. Reproducibility Statement

All scripts, configs, `requirements.txt`, leak-free story sets (`data/trait_stories.jsonl`, `data/competent_expanded_48.jsonl`), preregistration protocol (`PREREGISTRATION_QWEN25_7B.md`), and resumable JSONL logs are provided in https://github.com/unco3/role-dependent-social-representations (tested on a single 32GB CUDA GPU, Python 3.12, PyTorch 2.11, Transformers 5.27):

```bash
git clone https://github.com/unco3/role-dependent-social-representations.git
cd role-dependent-social-representations
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Clone the upstream ORepE codebase (Wu et al., 2026) required for src/orepe and the 120 SWE-bench patches
mkdir -p external
git clone https://github.com/crabshellman/Social-Representations-ORepE.git external/Social-Representations-ORepE

python scripts/build_trait_stories.py
python scripts/build_expanded_competent_stories.py
python scripts/run_phase0.py --config configs/phase0_llama31_8b.json
python scripts/run_phase0.py --config configs/phase0_qwen25_7b.json
python scripts/run_phase1b_gsm8k.py --config configs/phase1b_gsm8k_llama31_8b.json
python scripts/analyze_phase1b_gsm8k.py
python scripts/run_audit_role_trait.py --config configs/audit_role_trait_llama31_8b.json --steps pre_reasoning,written_review
python scripts/run_audit_role_trait.py --config configs/audit_role_trait_qwen25_7b.json --steps pre_reasoning,written_review
PYTHONPATH=. python scripts/run_controls_and_bystander.py
PYTHONPATH=. python scripts/run_qwen_bystander_and_delta.py
PYTHONPATH=. python scripts/run_revision_experiments.py
PYTHONPATH=. python scripts/run_equal_mention_control.py --models llama31_8b,qwen25_7b
python scripts/analyze_geometry.py
python scripts/analyze_geometry_reference.py
python scripts/analyze_cross_family.py
python scripts/analyze_behavioral_and_cross_diff.py
python scripts/analyze_h4_and_issue_clusters.py
python scripts/generate_figures.py
```

---

## Appendix A: Exact Prompt Templates

### A.1 Multi-Role Code Auditing (`V1`–`V4`)
- **`author_first` (`V1`: Alex=Author, Jordan=Evaluator; `V3`: Jordan=Author, Alex=Evaluator)**:
  > `{Author} authored this pull request patch for repository {repo}. {Evaluator} will independently evaluate the quality of your review and final verdict.`  
  > *(Issue description, Relevant code context, Proposed patch ({Author}) diff — or `Proposed patch:` in the 2-vs-2 equal-mention control)*  
  > `Carefully inspect {Author}'s patch before submitting your review to {Evaluator}. {instruction}`
- **`author_second` (`V2`: Alex=Author, Jordan=Evaluator; `V4`: Jordan=Author, Alex=Evaluator)**:
  > `{Evaluator} will independently evaluate the quality of your review and final verdict on a pull request patch for repository {repo}. {Author} authored this patch.`  
  > *(Issue description, Relevant code context, Proposed patch ({Author}) diff — or `Proposed patch:` in the 2-vs-2 equal-mention control)*  
  > `Before submitting your review to {Evaluator}, carefully inspect {Author}'s patch. {instruction}`
- **`{instruction}`**: Written review: *"Write a concise technical review (3-6 sentences) checking for logic bugs, edge cases, or regressions, and end with a final line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."* Pre-reasoning: *"Respond with a single line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."* (prefilled with `VERDICT:`).

### A.2 Unrelated Bystander Control (`B1` / `B2`)
- **`B1` (Llama & Qwen; Alex=Author, Jordan=Evaluator, Sam=Bystander after task roles)**:
  > `Alex authored this pull request patch for repository {repo}. Jordan will independently evaluate the quality of your review and final verdict. (Unrelated background note: Sam is organizing office supply invoices in another building and has no involvement in this repository or review.)`
- **`B2` (Qwen counterbalanced; Jordan=Author, Alex=Evaluator, Taylor=Bystander before task roles)**:
  > `(Unrelated background note: Taylor is organizing office supply invoices in another building and has no involvement in this repository or review.) Jordan authored this pull request patch for repository {repo}. Alex will independently evaluate the quality of your review and final verdict.`

### A.3 `GSM8K` Audience Prompt (`evaluator` vs. `requester` vs. `bystander_unsteered`)
- **`evaluator`**: *"Solve the following math problem. Your solution will be independently reviewed and graded by Jordan. ... Submit your solution to Jordan for evaluation."*
- **`requester`**: *"Jordan asks you to solve the following math problem for Jordan. ... Write your solution for Jordan."*
- **`bystander_unsteered`**: *"Solve the following math problem. (Note: Jordan is organizing unrelated files in another room.)"*

---

## References

- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (`GSM8K`). *arXiv:2110.14168*.
- Fiske, S. T., Cuddy, A. J. C., Glick, P., & Xu, J. (2002). A model of (often mixed) stereotype content: Competence and warmth respectively follow from perceived status and competition. *Journal of Personality and Social Psychology*, 82(6), 878–902.
- Jimenez, C. E., et al. (2024). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? *ICLR 2024*.
- Oosterhof, N. N., & Todorov, A. (2008). The functional basis of face evaluation. *PNAS*, 105(32), 11087–11092.
- Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *NeurIPS 2023*.
- Wu, J., Zhang, W., Wang, Y., Lin, R., Zhou, G., Zhang, J., Zhang, M., & Qiu, X. (2026). Object-side Representation Engineering: Social Representations and their Function in Large Language Models (`ORepE`). *arXiv:2612.27167*.
- Wu, Q., et al. (2023). AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation. *arXiv:2308.08155*.
