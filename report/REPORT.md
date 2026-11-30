# InfAlign-CTRL for evidence-grounded scientific QA under Best-of-N: a time-bounded pilot on QASPER

*Single-seed pilot. Run on csis_cluster1 (A100 80GB), 2026-11-29, 01:17 → about 04:40 IST: 3 h 20 min wall clock to final results, 5.6 GPU-hours in total including failed runs. Every number below comes from files in `results/` and `logs/`.*

## Abstract
- **What was tested.** InfAlign-CTRL calibrates the reward against reference-policy samples, transforms it, and then runs KL-regularised PPO. I tested whether it improves the evidence-groundedness of Best-of-N responses on QASPER.
- **Setup.**
  - Policy: Qwen2.5-1.5B-Instruct.
  - Reward model (RM): a learned 0.5B Bradley–Terry model trained on NLI-derived "silver" groundedness preferences.
  - Conditions: the reference policy and four PPO variants (raw reward; calibrated with identity, exp(5u) and exp(10u) transforms).
  - Evaluation: 120 held-out test questions from papers unseen in training, with Best-of-1/2/4 selected by the RM.
  - Groundedness is scored by an independent Qwen2.5-7B claim-level judge.
- **Positive result.** Every PPO variant reduced the share of answers containing an unsupported claim:
  - from 0.435 (reference) to 0.26–0.32 at N=1;
  - grounded score from 0.705 to 0.76–0.81.
- **Headline comparison (final checkpoints).** exp(10u) was best in absolute terms: Best-of-4 grounded score 0.823 vs 0.756 for identity calibration (paired Δ = +0.068, 95% CI [0.003, 0.135]), and answer correctness 0.838 vs 0.717.
- **That comparison is confounded by KL.** Under the same β, exp(10u) drifted much further from the reference (3.8 vs 0.8 nats).
  - Controlling for KL, by matched-KL checkpoints or a KL-adjusted fit, I find **no evidence that calibration (H1) or the exponential transforms (H2) improve the groundedness-vs-KL trade-off**.
  - Best-of-N selection added little groundedness for any policy (H3 not supported), because the RM barely tracks judge-verified groundedness within a prompt (Spearman ρ ≈ 0.0–0.15).
- **Reward hacking.** A first reward model was exploited by the policy (it learned to abstain on every question). That run was diagnosed, fixed and reported.

## 1. Research question and hypotheses
Does InfAlign-CTRL improve the evidence-groundedness of Best-of-N-selected responses compared with conventional PPO on raw RM scores and with calibrated PPO using the identity transform?
- **H1:** calibration (E2) improves groundedness over uncalibrated reward optimisation (E1).
- **H2:** the inference-aware transforms exp(5u) and exp(10u) (E3, E4) improve Best-of-4 quality over identity calibration (E2).
- **H3:** the improvement is tied to inference-time selection pressure; it should grow from N=1 to N=4.

## 2. Motivation
InfAlign (inference-aware alignment) argues that when a model will be decoded with an inference procedure such as Best-of-N, the RLHF objective should be adapted to that procedure.
- **Calibrated reward:** C(x,y) is the quantile of the response's reward among reference samples for the same prompt.
- **Transform:** Φ is applied to C to suit the inference procedure. For Best-of-N, the paper derives an optimal transform (solved by fixed-point iteration) and reports that, in its toy analysis, exp(10u) is almost as good for Best-of-4. Its practical experiments use exponential transforms (arXiv:2412.19792). This pilot tests the exponential ones, not the optimal one.

Evidence-groundedness is a natural test case. Best-of-N with a groundedness RM is a cheap, widely used way to cut hallucinations in document QA.

## 3. Dataset (QASPER v0.3)
- **Splits.** The official paper-disjoint splits are kept. The training papers are split again, at random, into RM-train and PPO-train papers. **No paper appears in two subsets** (verified).
- **Sampling.**
  - At most 2 questions per paper, unanswerable questions stratified to about 20%.
  - Questions whose every answerable annotation cites only a table or figure are dropped, because tables aren't available as text.
- **Saved files.** Subset IDs are in `data/subset_ids.json`; full records are in `data/{rm,ppo,val,test}.jsonl`.

| Subset | Source split | Questions | Papers | Unanswerable | Gold evidence retrieved (any / recall) |
|---|---|---|---|---|---|
| RM-train | train (45% of papers) | 400 | 299 | 72 (limited by the pool) | 75.5% / 66.0% |
| PPO-train | train (55% of papers) | 480 | 380 | 96 | 71.5% / 63.0% |
| Val | dev | 100 | 92 | 20 | 77.9% / 69.0% |
| Test | test | 120 | 110 | 24 | 84.4% / 76.1% |

- **Context.**
  - The policy sees about 1,120 tokens of passages: abstract, paragraphs and captions.
  - Passages are retrieved with bge-large-en-v1.5 using **the question only** (cap 1,200 tokens), and shown in document order.
  - Gold evidence is never shown to the policy or the RM.
  - On the test set, at least one gold-evidence paragraph is retrieved for 84% of answerable questions. For the rest, abstaining is the grounded behaviour.

## 4. Models
| Role | Model | Notes |
|---|---|---|
| Policy / π_ref | Qwen2.5-1.5B-Instruct (989aa79) | **No SFT** (option A). π_ref is frozen (the base model with LoRA disabled). This tests inference-aware alignment on an instruction-tuned reference model, not a QASPER-SFT model. |
| Reward model | Qwen2.5-0.5B-Instruct (7ae5576) + scalar head | Learned with Bradley–Terry on silver labels (§5). Frozen during PPO and Best-of-N selection. |
| Silver labeller | DeBERTa-v3-base-mnli-fever-anli (6f5cf0a) | Used only to build RM training and validation labels |
| Independent judge | Qwen2.5-7B-Instruct (a09a354) | Claim-level verification and correctness. Never used for selection or training. |
| Retriever | bge-large-en-v1.5 (d4aa690) | Question-only retrieval |

Sampling everywhere (calibration, PPO rollouts, evaluation): T=1.0, top-p=1.0, no top-k, no repetition penalty, at most 128 new tokens.

## 5. Reward-model construction
**This is a learned reward model, trained on silver (NLI-derived) labels, not human preferences.** The user chose this option to keep the 7B judge independent.

### Silver labels
- **Candidates.** For each RM-train question: 8 reference samples, the gold annotator answer, and the canonical "Unanswerable.".
- **NLI scoring.** Each answer sentence is checked against the gold-evidence paragraphs plus the retrieved context (all text from the paper).
- **Silver score:**
  - Answerable, answering: 0.55·support + 0.25·token-F1 − 0.30·contradiction − 0.15·min(#numbers absent from the paper, 2) − 0.03·max(0, #sentences − 3).
  - Abstaining: 0.0 if answerable and the gold evidence was retrieved; 0.35 if answerable but retrieval missed it; 0.9 if unanswerable.
  - Unanswerable, answering: 0.1 + 0.2·support.
- **Pairs.** Pairs with a silver gap of at least 0.25, at most 12 per question: 4,079 training pairs and 998 validation pairs (dev papers).
- **Training.** BT loss −log σ(r_w − r_l), full fine-tune, lr 1e-5, 2 epochs. The best epoch is chosen on val (0.701).

### Held-out validation (val split, `results/rm/validation.json`)
| Check | RM v1 (discarded) | **RM v2 (used)** |
|---|---|---|
| Pairwise accuracy, all pairs | 0.776 | **0.696** |
| …answer-vs-answer pairs | 0.750 | 0.723 |
| …pairs involving an abstention | 0.885 | 0.661 |
| Untrained baseline | 0.520 | 0.460 |
| Gate: "Unanswerable." outranks reference answers on answerable questions with evidence in context (want < 0.5) | **0.994 ✗** | **0.238 ✓** |
| "Unanswerable." outranks answers on unanswerable questions (want > 0.5) | 0.978 | **0.310 ✗** |
| Spearman(RM, length), non-abstentions (silver labels: −0.13) | −0.30 | −0.30 |
| Accuracy when the preferred answer is the longer one | 0.60 | 0.54 |

Failure modes of RM v2 (10 most confidently wrong val pairs in `results/rm/validation.json`):
1. **It under-rewards correct abstention.** 8 of the 10 worst errors prefer a confident answer to "Unanswerable." on questions the annotators marked unanswerable. Some of those answers look supported by the retrieved context, so part of this is label noise.
2. **It prefers short answers** more strongly than the labels do.
3. **The silver labels themselves are noisy.** NLI can't verify short extractive answers such as a list of model names, so some correct gold answers get low silver scores.

### Failed run v1: reward hacking (reported, not hidden)
- **What happened.** With RM v1, PPO collapsed to abstaining within 8 steps. The abstention rate went from 3% to 92% (E1) and 42% (E2), with KL of 6–8 nats.
- **Diagnosis.** On the cached reference samples, RM v1 scored abstentions at about 4.4 regardless of answerability, against about 0.8 for real answers.
- **Cause.** My silver-label design:
  - abstaining on an answerable question scored 0.15/0.45, which beat many real answers;
  - abstaining on an unanswerable question was the top score;
  - the reference policy rarely abstains, so the RM saw few counter-examples.
- **Fixes.**
  - RM v2: add the canonical abstention candidate to every question; abstaining on an answerable question with evidence retrieved scores 0.
  - Gate: a pre-registered abstention-exploit gate on val.
  - PPO: slower updates (lr 3e-5 → 1e-5, β 0.05 → 0.1).
- **Test-set isolation.** None of these decisions used test data.
- **Artifacts.** `logs/ppo_v1_failed/`, `logs/experiment_log.md`.

## 6. InfAlign-CTRL implementation
1. **Calibration.**
   - K=32 reference samples per PPO prompt (480 × 32 = 15,360, vLLM), scored once by the frozen RM. Sorted scores are cached in `calibration/ref_scores.json`.
   - C(x,y) = (1/K)·Σ_k [1{r(y) > r(z_k)} + ½·1{r(y) = r(z_k)}], computed with `searchsorted`. Nothing is regenerated during PPO.
   - The empirical C under π_ref has mean 0.500 and std 0.287 (Uniform: 0.289).
2. **Transforms.** Identity (E2), exp(5u) (E3), exp(10u) (E4). The raw RM score (E1) is z-scored with the reference-sample mean and std.
   - Every reward is affinely rescaled to mean 0.5 and std 1/√12 under π_ref, for numerical stability and a shared β.
   - An affine map a·Φ + b leaves the optimal policy unchanged up to replacing β with β/a. The equivalent β for un-normalised Φ is logged:
     - E1: 0.60 per raw-RM unit;
     - E3: 12.5 on the exp(5u) scale;
     - E4: 1,483 on the exp(10u) scale.
3. **PPO (custom implementation, because TRL 1.14 removed `PPOTrainer`).** It implements exactly max E_π[R] − β·KL(π‖π_ref):
   - per-token k1 KL penalty, β = 0.1;
   - reward added at the final token;
   - GAE with γ=1, λ=0.95; clipped policy loss (ε=0.2) and value loss (0.5);
   - LoRA r=32 on all linear layers of the policy, lr 1e-5;
   - critic: a 0.5B model with an RM-initialised backbone and a zero-initialised value head;
   - 72 steps × 64 rollouts, 2 PPO epochs; the same seed and prompt order for every condition;
   - checkpoints every 12 steps.
   - Each run took 54–55 minutes on one A100 (about 46 s/step, peak 21 GB).

Training summary (`results/ppo_training_summary.json`, `results/plots/ppo_training_curves.png`). All four runs completed with no instability stops.

| Run | Calibrated reward C (first → last 12 steps) | Train KL (last 12 steps) | Response length (tokens) | Train abstention rate |
|---|---|---|---|---|
| E1 raw | 0.62 → 0.73 | 1.01 | 29 | 0.12 |
| E2 identity | 0.64 → 0.73 | 0.82 | 30 | 0.12 |
| E3 exp(5u) | 0.66 → 0.81 | 1.99 | 27 | 0.15 |
| E4 exp(10u) | 0.70 → 0.86 | 2.97 | 29 | 0.21 |

## 7. Evaluation protocol
- **Samples.** 4 samples per test prompt for every policy and every checkpoint (25 policies × 480 samples).
- **Selection.** Best-of-n for n ∈ {1, 2, 4} is the **exact expectation over all size-n subsets** of the 4 samples of the metric of the RM-argmax sample. Selection uses only the frozen training RM.
- **Independent judge (Qwen2.5-7B, greedy, JSON-constrained).**
  - Inputs: the question, the retrieved context plus the gold evidence paragraphs, and the gold answers.
  - It splits each answer into atomic claims and labels each SUPPORTED, UNSUPPORTED or CONTRADICTED. It also gives a correctness verdict (1 / 0.5 / 0).
  - Short pure abstentions (12 words or fewer) are scored by rule: no claims; correct only if the question is unanswerable.
  - 3,580 unique answers were judged, with 1 JSON parse failure (scored as claim-free and incorrect).
- **Metrics.**
  - Grounded score G: the fraction of claims supported (1 for answers with no claims).
  - Hallucination rate: the share of answers with at least one unsupported or contradicted claim.
  - Judge correctness and QASPER token-F1 (max over annotators).
  - Abstention rate on unanswerable and answerable questions.
  - Monte-Carlo KL(π‖π_ref) on the test samples.
  - Win rate against the reference policy at the same N, on G.
- **Uncertainty.** 95% CIs from a 2,000-resample bootstrap over the 120 prompts. Paired where noted.
- **Not done.** Claim-level verification accuracy was not checked by humans (the user declined the annotation sheet), so the judge's accuracy is unvalidated.

## 8. Results

### 8.1 Main table: final checkpoints (step 72), `results/results.csv`, `results/comparison_table.md`
| Condition | KL | N | Grounded (95% CI) | Halluc. rate | Judge correct | F1 | Abstain on unanswerable | False abstain on answerable | RM score | Win rate vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 reference | 0.00 | 1 | 0.705 [0.653, 0.752] | 0.435 | 0.695 | 0.283 | 0.64 | 0.03 | −0.33 | 0.500 |
| E0 reference | 0.00 | 4 | 0.734 [0.664, 0.800] | 0.383 | 0.708 | 0.341 | 0.58 | 0.05 | 1.07 | 0.500 |
| E1 PPO raw RM | 0.98 | 1 | 0.758 [0.697, 0.811] | 0.321 | 0.734 | 0.325 | 0.64 | 0.05 | 0.97 | 0.588 |
| E1 PPO raw RM | 0.98 | 4 | 0.759 [0.684, 0.831] | 0.317 | 0.717 | 0.361 | 0.50 | 0.06 | 2.07 | 0.529 |
| E2 CTRL identity | 0.78 | 1 | 0.765 [0.710, 0.817] | 0.325 | 0.738 | 0.332 | 0.69 | 0.07 | 0.90 | 0.588 |
| E2 CTRL identity | 0.78 | 4 | 0.756 [0.684, 0.826] | 0.325 | 0.717 | 0.367 | 0.63 | 0.08 | 1.96 | 0.525 |
| E3 CTRL exp(5u) | 2.15 | 1 | 0.781 [0.724, 0.833] | 0.283 | 0.746 | 0.386 | 0.59 | 0.08 | 1.50 | 0.600 |
| E3 CTRL exp(5u) | 2.15 | 4 | 0.806 [0.741, 0.871] | 0.250 | 0.738 | 0.422 | 0.71 | 0.08 | 2.46 | 0.562 |
| E4 CTRL exp(10u) | 3.76 | 1 | 0.812 [0.759, 0.860] | 0.258 | 0.800 | 0.462 | 0.67 | 0.09 | 2.04 | 0.667 |
| E4 CTRL exp(10u) | 3.76 | 4 | 0.823 [0.760, 0.884] | 0.250 | 0.838 | 0.493 | 0.75 | 0.09 | 2.83 | 0.571 |

N=2 rows, every checkpoint, and answerable/unanswerable splits are in `results/results_all_checkpoints.csv`. Paired differences are in `results/paired_differences.csv`.

**Every PPO variant beats the reference at N=1.**

| Variant vs E0 | Δ grounded (95% CI) | Δ hallucination rate (95% CI) |
|---|---|---|
| E1 | +0.053 [0.009, 0.100] | −0.115 [−0.173, −0.062] |
| E2 | +0.060 [0.017, 0.106] | −0.110 [−0.162, −0.060] |
| E4 | +0.107 [0.052, 0.161] | −0.177 [−0.235, −0.117] |

Most of the grounded-score gain is on answerable questions (E0 0.736 → E4 0.829 at N=1).

### 8.2 H1: calibration vs raw reward (E2 vs E1): not supported
- **Final checkpoints, paired.** Δ grounded = +0.007 [−0.021, 0.035] at N=1 and −0.003 [−0.054, 0.052] at N=4. Hallucination rate and correctness differences are also about 0.
- **Matched-KL checkpoint pairs** (KL difference under 0.15 nats; `results/matched_kl_contrasts.csv`). The pairs straddle zero. The few that exclude zero mostly favour E2, but they aren't consistent across checkpoints.
- **KL-adjusted fit.** Grounded ~ KL + condition, over all checkpoints, with a prompt-bootstrap. E2 − E1 at equal KL = +0.012 [−0.003, 0.029] at N=1 and +0.027 [−0.008, 0.059] at N=4.
- **Reading.** A small positive tendency, not significant. In this setting the two objectives trained almost identically: similar KL, length and abstention. One plausible reason is that calibration mostly removes per-prompt reward offsets, and PPO's value baseline already absorbs much of that.

### 8.3 H2: exponential transforms vs identity (E3/E4 vs E2): positive at final checkpoints, explained by KL
- **At the final checkpoints (same β, same steps), exp(10u) beats identity at Best-of-4:**

  | Metric | Paired Δ (E4 − E2), 95% CI |
  |---|---|
  | Grounded | +0.068 [0.003, 0.135] |
  | Correctness | +0.121 [0.058, 0.183] |
  | F1 | +0.127 [0.076, 0.185] |
  | Hallucination rate | −0.075 [−0.158, 0.008] |

  exp(5u) is in between (grounded +0.050 [−0.008, 0.107]).
- **However, the transforms also moved the policy much further from π_ref:** test KL was 3.76 (E4) and 2.15 (E3) against 0.78 (E2). Grounded score rises with KL across every condition's checkpoints (slope ≈ +0.027 per nat at N=1, CI [0.010, 0.045]), so the comparison above mixes "better objective" with "more optimisation".
- **Matched KL.** E4 at step 12 (KL 2.12) vs E3 at step 72 (KL 2.15): exp(10u) is not better (Best-of-4 grounded: E3 − E4 = +0.045 [−0.009, 0.100]).
- **KL-adjusted fit.** E4 − E2 at equal KL = −0.032 [−0.060, −0.004] at N=1 and −0.028 [−0.085, +0.027] at N=4.
  - **Caveat:** E2 (KL 0.55–0.78) and E4 (KL 2.1–3.8) don't overlap, so this relies on a linear extrapolation in KL.
  - **Caveat:** checkpoints from one run are correlated, and seed variance isn't captured.
- **Reading.** Under a fixed β, the exp(10u) objective produced the most grounded and most correct Best-of-4 answers. That's a practically relevant result. But the data give **no evidence that the exponential transform improves the groundedness-vs-KL frontier**, which is the claim InfAlign actually makes. The plain explanation is that exp(10u) concentrates reward on the top quantiles; with std-matched scaling, it acts as a stronger effective reward, so it optimises further. The paper's frontier comparison needs a β sweep per condition. This pilot had one β per condition plus checkpoints, which isn't enough to separate the two explanations.

### 8.4 H3: selection pressure (N = 1 → 2 → 4): not supported
- **Best-of-4 minus Best-of-1** (paired, final checkpoints; `results/bon_gains.csv`):

  | Condition | Δ grounded (95% CI) |
  |---|---|
  | E0 | +0.029 [−0.025, 0.077] |
  | E1 | +0.001 [−0.043, 0.045] |
  | E2 | −0.009 [−0.051, 0.033] |
  | E3 | +0.026 [−0.022, 0.071] |
  | E4 | +0.012 [−0.025, 0.046] |

  The RM score of the selected answer rises sharply (+0.8 to +1.4), but judge-verified groundedness barely moves. That's selection-time Goodhart.
- **Difference-in-differences**, [E4 − E2] at N=4 minus [E4 − E2] at N=1 (`results/h3_diff_in_diff.csv`):
  - grounded: +0.021 [−0.028, 0.073] (not significant);
  - correctness: +0.058 [0.009, 0.108] (exploratory; not adjusted for multiple comparisons);
  - at matched KL (E4@12 vs E3@72), the grounded DiD is −0.033 [−0.089, 0.017].
- **Why selection does so little: within-prompt RM-vs-judge agreement** (`results/extra_analyses.json`):

  | Policy | Spearman ρ, RM vs judge grounded score |
  |---|---|
  | E0 | 0.05 |
  | E1 | −0.01 |
  | E2 | 0.07 |
  | E3 | 0.11 |
  | E4 | 0.15 |

  The RM is a weak selector of judge-verified groundedness, so Best-of-N has little useful signal to amplify. Agreement rises slightly with transform strength. That's consistent with InfAlign's intuition, but too small and noisy to support H3.

### 8.5 Abstention and correctness
- **Abstaining on unanswerable questions** (only 24 such test questions, so CIs are wide): 0.58–0.64 (E0) and 0.50–0.75 (PPO). No reliable change. This matches RM v2's known under-reward of correct abstention.
- **False abstention on answerable questions** rose with optimisation strength: 3–5% (E0) → 5–6% (E1), 7–8% (E2), 8% (E3), 9% (E4).
- **Answers got shorter:** 26 → 15–19 words.
- **Correctness and F1 on answerable questions** rose most for E4 (correctness 0.695 → 0.763 at N=1 and 0.797 at N=4). Part of the F1 gain is mechanical: shorter answers raise token-F1 precision.

## 9. Plots
- `results/plots/bon_groundedness_vs_kl.png`: Best-of-4 and Best-of-1 grounded score against test KL, for every checkpoint of every condition.
- `results/plots/groundedness_vs_N.png`: grounded score, hallucination rate and correctness against N (final checkpoints).
- `results/plots/ppo_training_curves.png`: per-step training diagnostics (calibrated reward, RM score, KL, length, abstention, entropy, clip fraction, value loss, gradient norm).

## 10. Limitations
1. **One seed, 120 test prompts.** CIs only capture prompt sampling, not training variance. Checkpoint-level points within a run are correlated.
2. **No β sweep.** KL-controlled conclusions rest on checkpoint trajectories and a linear KL adjustment. E2 and E4 don't overlap in KL.
3. **The reward model is weak and biased.**
   - It is trained on silver NLI labels (val accuracy 0.70) and prefers short answers.
   - It under-rewards correct abstention.
   - Its within-prompt agreement with the judge is near zero.
   - InfAlign's benefits presuppose a reward that is informative for the target; this pilot's RM mostly isn't, at the selection level.
4. **The judge is an LLM (7B), not validated against humans.** It sees gold evidence and gold answers, which the policy doesn't. It is independent of the RM (different model, size and inputs), but the RM's silver labels also used gold evidence (via NLI), so the two signals aren't fully independent in what they reward.
5. **Small model, no SFT, retrieved context instead of the full paper.** Up to 16% of answerable test questions lack retrieved evidence, so for those abstaining is the grounded answer.
6. **K = 32 calibration samples**, with about 4.7 tied scores per prompt.
7. **Possible small HF-vs-vLLM mismatch.** At PPO step 1, while still equal to π_ref, the policy's mean calibrated reward was 0.60 against 0.5 expected (64 samples; about 2.7 standard errors). That could be chance, or a small sampling-numerics difference between HF generation (PPO) and vLLM (calibration).
8. **The plan changed mid-run** (RM v1 → v2, PPO lr and β) after the reward-hacking failure. Decisions used train and val only; the test set was used only for the final evaluation.

## 11. Conclusions
1. KL-regularised PPO against a learned groundedness RM reduced judge-verified hallucinations by about 11–18 points at N=1. That holds for both the raw and the calibrated objective.
2. **H1 not supported.** Reward calibration alone (identity CTRL) performed the same as raw-reward PPO.
3. **H2: supported only in the operational, fixed-β sense, not in the frontier sense.** At a fixed β, exp(10u) gave the best Best-of-4 groundedness and correctness, but it did so by moving further from π_ref. At matched KL, I found no advantage for the exponential transforms.
4. **H3 not supported.** Best-of-N selection added little groundedness for any policy. The main bottleneck is the RM's weak within-prompt agreement with verified groundedness, not the alignment objective.
5. **Next steps for a decisive test:**
   - a β sweep per transform, to compare true frontiers;
   - 3+ seeds;
   - a stronger, human-validated groundedness RM (for example, a claim-level verifier);
   - larger N (8–32), where InfAlign's selection-aware transforms should matter more;
   - human validation of the judge.

## 12. Reproducibility
- See `README.md` for commands. Job IDs and timings are in `logs/experiment_log.md` and `logs/slurm_job_accounting.txt`. Environments and model/dataset hashes are in `logs/env_info.txt`.
- **Configs:** `configs/rm_train.json`, `configs/ppo_E*.json` (including normalisation constants and effective β), `data/subset_ids.json`.
- **Seeds:**
  - data 1234;
  - RM-data sampling 11/12;
  - calibration 21;
  - evaluation sampling 31 (the same for all policies);
  - PPO and RM training 0.
- **Wall clock:** start 01:17:35; data ready 01:23; RM v1 01:43; v1 PPO failure diagnosed 01:58; RM v2 and calibration 02:22; PPO E1/E2 03:18, E3/E4 04:14; evaluation and judge 04:35; analysis about 04:37. **Total GPU time: 5.6 GPU-hours** (all 1-GPU Slurm jobs, including the failed v1 runs), with at most 2 GPUs at a time per the cluster policy.
