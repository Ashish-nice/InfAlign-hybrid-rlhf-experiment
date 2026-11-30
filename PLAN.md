# InfAlign-CTRL on QASPER: execution plan (Phases A–B)

Status: **draft, waiting for approval.** No downloads, installs or training jobs have been started.
Written 2026-11-29. The 8-hour clock starts when the plan is approved.

---

## A. Hardware and software assessment (checked live)

| Item | Finding | Consequence |
|---|---|---|
| Cluster | 5 nodes (`csis.mn1`, `cn1`–`cn4`), each 2× A100 80GB PCIe, 128 cores, about 240 GB RAM, Slurm 23.11 | Every GPU run goes through `sbatch`. The login node blocks GPU use. |
| My limits | At most **2 GPUs, 64 CPUs, 200G RAM across all running jobs**, 5 jobs. GPU partitions allow up to 48 CPUs / 96G per job. Time limits: gpu-short 8 h, gpu-long 12 h. | At most 2 GPU jobs at once. Each job: 1 GPU, 16 CPUs, 80G. |
| Free right now | 5 of 10 GPUs are idle (cn4 fully idle) | Queue wait should be short, but it isn't guaranteed. |
| GPU probe | 1-GPU job on cn2: torch 2.6.0+cu124, CUDA OK, bf16 OK | The `laama` env works on the GPU nodes. |
| Python envs | `laama`: torch 2.6, transformers 5.15, **TRL 1.14 (no `PPOTrainer`)**, PEFT 0.21, accelerate, datasets 5.0, bitsandbytes. `gorang-llm` is similar but has no TRL. | **No vLLM, flash-attn, DeepSpeed, OpenRLHF or verl installed anywhere.** |
| Cached models | Qwen2.5-**7B**-Instruct (15G, complete), DeBERTa-v3-base-mnli-fever-anli (NLI), bge-large-en-v1.5, GritLM-7B, e5-mistral-7b, MiniLM. The Llama-2-70b folder is empty. | **Qwen2.5-1.5B/3B-Instruct are not cached.** There's no groundedness reward model to reuse. |
| Datasets | QASPER is not cached. It is available on HF as parquet, and as tgz from AllenAI S3. | Download is about 30 MB. |
| Network / auth | HF Hub and PyPI reachable. No HF token (Qwen isn't gated, so none is needed). No wandb login. | Tracking uses TensorBoard/CSV logs on disk. |
| Storage | Scratch: about **28 GB free** of the 100 GB quota. Home: about 265 GB free. | Models, caches and checkpoints go in `~/scratch/infalign/` (about 10 GB estimated). Code, configs and results stay in this project folder. |

## B. Design (changes to the ChatGPT spec are marked ★)

### Data (QASPER v0.3)
- The official splits are already **paper-disjoint** (train 888 papers / 2,593 questions; dev 281 / 1,005; test 416 / 1,451). I'll verify these counts after download.
- ★ The training split is divided into two groups of papers with no overlap: **RM-train** (about 400 questions) and **PPO-train** (about 480 questions). This way PPO doesn't optimise against a reward model that has already seen those prompts.
- **Val**: 100 questions from dev, used for reward-model validation and checkpoint choice. **Test**: 120 questions from test, used only for the final evaluation.
- At most 2 questions per paper. ★ Unanswerable questions are stratified to about 20% of each split (about 10% occur naturally). All metrics are reported separately for answerable and unanswerable questions.
- ★ **Context**: full papers are 5–10k tokens, which makes PPO rollouts too slow. Instead, the top paragraphs are retrieved using the **question only**, with bge-large (cached), capped at about 1,200 tokens. Gold evidence is never shown to the policy. **Gold-evidence recall of the retrieved context is reported for each split.**
- The paper IDs and question IDs for each split are saved to `data/subset_ids.json` and used by every condition.

### Policy
- **Qwen2.5-1.5B-Instruct** (about 3 GB download). 3B would roughly double the cost of every PPO and calibration step, and without vLLM that doesn't fit in 8 h. 7B is used as the judge instead (see Evaluation).
- **No SFT (option A).** The experiment tests inference-aware alignment on an instruction-tuned reference policy, not a QASPER-fine-tuned one.
- The prompt asks for a concise answer that uses only the supplied context, or "Unanswerable." if the context doesn't contain the answer. Sampling uses T=1.0, top-p=1.0, at most 128 new tokens. The same settings are used for calibration, PPO and Best-of-N.

### Reward model: learned, trained with Bradley–Terry
- Base: **Qwen2.5-0.5B-Instruct** (about 1 GB download) plus a scalar head. Input: (question, retrieved context, answer). It never sees gold evidence.
- ★ **Preference labels (silver, no API):**
  - For each RM-train question, I sample 8 reference answers and add the gold answer as one more candidate.
  - Each candidate is scored with DeBERTa-NLI: the gold evidence must entail the answer's sentences.
  - Penalties: numbers that don't appear in the paper, and claims the evidence contradicts.
  - Abstention: abstaining is rewarded on unanswerable questions and penalised on answerable ones.
  - Short answers are favoured slightly when tied, to avoid a verbosity bias.
  - Pairs are kept only if their score difference exceeds 0.3, giving about 4k pairs.
- Training uses BT loss, 1–2 epochs. **Held-out pairwise accuracy is measured on val pairs** (built the same way from dev). I'll also report a length-bias check and 10 failure cases.
- These labels come from NLI against gold evidence, not human preferences. The report says so.

### InfAlign-CTRL
1. **Calibration**: draw K=32 reference samples for each PPO-train prompt (480 × 32 = about 15k generations) and score them with the frozen RM. The sorted scores are cached. The calibrated reward is `C(x,y) = (#{z: r>z} + 0.5·#{ties})/K` via `searchsorted`. Nothing is regenerated during PPO.
2. **Transforms**: identity, exp(5u) and exp(10u). ★ For numerical stability, each transformed reward is **rescaled by an affine map** so that its standard deviation under π_ref equals that of the identity (1/√12). An affine rescaling only changes the effective β by a known constant, which I'll record per condition. E1 (raw RM score) gets the same std-matching rescaling.
3. ★ **PPO: a custom PyTorch implementation (about 300 lines)**, because TRL 1.14 has removed `PPOTrainer`. Writing it gives the exact objective `E[Φ(C)] − β·KL`, with:
   - a LoRA policy (r=32) and a separate LoRA adapter plus value head for the critic;
   - the frozen reference = the base model with adapters disabled;
   - a per-token KL penalty, the sequence reward on the final token, GAE (γ=1, λ=0.95), clip 0.2;
   - 32 prompts × 2 samples per step, 2 PPO epochs, β=0.05, and the same seed for every condition.
   - Logged: policy and value loss, entropy, KL, RM score, calibrated reward, clip fraction, gradient norm, peak GPU memory.
   - Checkpoints every 15 steps. ★ **The checkpoints double as a KL sweep** for the groundedness-vs-KL plot. The original paper compares methods along reward-vs-KL curves, so this matches its setup.
4. A 5-step pilot of E2 measures the time per step. The number of steps (target about 60, or 4 epochs) is then set to fit the budget.

### Conditions
E0 reference · E1 raw-RM PPO · E2 CTRL-identity · E3 CTRL-exp5 · E4 CTRL-exp10. They run two at a time (2 GPUs). If time runs short, E3 is the first to be dropped.

### Evaluation
- For each final policy (plus intermediate checkpoints if time allows): **4 samples per test prompt**. The RM picks the best. ★ Best-of-1/2/4 is computed as the **exact expectation over all size-n subsets** of the 4 samples, which has lower variance than a single draw.
- **Independent judge: Qwen2.5-7B-Instruct** (cached; a different model, size and information source from the RM).
  - Inputs: the question, the retrieved context plus the gold evidence paragraphs, and the gold answers.
  - It splits each answer into claims and labels each claim supported, unsupported or contradicted. It also gives a correctness verdict and an abstention verdict.
  - The judge doesn't pick candidates; it only scores them.
- **Metrics:**
  - Supported-claim fraction, and the share of answers with at least one unsupported claim.
  - QASPER token-F1 (the official metric, max over annotators) plus the judge's correctness verdict.
  - Abstention precision and recall on unanswerable questions.
  - KL to the reference (Monte Carlo estimate over the samples).
  - Best-of-4 win rate against the reference policy's Best-of-4, as in the paper.
  - Bootstrap 95% CIs over prompts.
- RM-selected scores and judge-verified scores are reported **in separate columns**.
- If you'd like it: a 40-claim CSV for manual checking of the judge. I won't label it myself and call that human evaluation.

### Time budget (estimates; the pilot will replace them with measurements)

| Stage | Est. wall clock |
|---|---|
| Env setup, downloads, data and retrieval | 40 min |
| RM data generation, NLI labels, RM training and validation | 40 min |
| Calibration: 15k samples plus scoring, on 2 GPUs | 35 min |
| PPO: 4 conditions × about 35 min, 2 at a time | 80 min |
| Best-of-N generation plus 7B judging (about 2.4k answers) | 60 min |
| Analysis, plots, report | 30 min |
| **Total** | **≈ 4.8 h**, plus about 1.5 h buffer for queue waits and debugging |

**Stop rule:**
- No new expensive job is started if its estimated finish is past **7h15m**.
- When time runs short, cut in this order: drop E3, then intermediate checkpoint evals, then reduce the test set to 100.
- Anything incomplete is reported as incomplete.

### Known deviations from the paper
- Small policy, no SFT.
- Retrieved context instead of the full paper.
- A silver-label RM instead of human preferences.
- K=32.
- One β per condition, with the KL sweep coming from checkpoints.
- Std-matched affine reward scaling.
- A single seed.
- An LLM judge instead of human raters.
