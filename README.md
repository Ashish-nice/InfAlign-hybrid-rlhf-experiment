# Blending Best-of-N and Worst-of-N rewards in InfAlign — experiments on QASPER

CS F317 project (Ashish Peddi, Anshuman Pathak). This repository contains:

1. **End-semester experiment (main):** an **InfAlign hybrid reward** `Phi_hyb(u) = a*Phi_BoN(u) + (1-a)*Phi_WoN(u)` (t = 8, a = 0.5),
   trained with KL-regularised PPO on Qwen2.5-1.5B-Instruct for evidence-grounded QA (QASPER), compared with the pure
   Best-of-N and Worst-of-N curves and the plain calibrated reward, and evaluated on Best-of-N **and** Worst-of-N win rates
   with an independent 7B judge. Report: `report_endsem/` (LaTeX), slides: `presentation/`.
2. **Earlier pilot:** InfAlign-CTRL (identity, exp(5u), exp(10u)) vs raw-reward PPO on the same data (`report/REPORT.md`).

## End-semester experiment: how to run
```bash
# PPO with the hybrid reward and its two components (same data, RM, calibration cache and settings as the pilot)
sbatch slurm/run_gpu.sh laama scripts/ppo.py --cond hybrid --alpha 0.5 --t 8 --run E5_hybrid --steps 72 --save_every 12 --lr 1e-5 --beta 0.1
sbatch slurm/run_pair.sh "--cond bon --run E6_bon8 --t 8 --steps 72 --save_every 12 --lr 1e-5 --beta 0.1" \
                         "--cond won --run E7_won8 --t 8 --steps 72 --save_every 12 --lr 1e-5 --beta 0.1"
sbatch slurm/eval_pipeline.sh "$(cat slurm/eval_specs_C.txt)"     # 4 answers/question, every checkpoint
sbatch slurm/eval16.sh                                            # 16 answers/question, final checkpoints (+ judge)
python scripts/analyze_hybrid.py                                   # -> results/hybrid/
python scripts/analyze_hybrid.py --scored evaluation16/scored --out results/hybrid16 --ns 1 2 4 8 16
python scripts/hybrid_matched_kl.py                                # equal-KL comparison -> results/hybrid/
python presentation/build_slides.py                                # adds the QASPER slides to the compiled deck
```

## End-semester key results (16 answers/question, final checkpoints, selection by the reward model)
| Reward | KL | Single | Best-of-4 | Worst-of-4 | Worst-of-16 |
|---|---|---|---|---|---|
| Plain rank | 0.79 | 52.3% | 51.6% | 53.1% | 52.9% |
| BoN curve (t=8) | 2.78 | 54.2% | 51.3% | 56.7% | 58.8% |
| WoN curve (t=8) | 0.19 | 50.7% | 50.0% | 51.0% | 45.4% |
| **Hybrid (a=0.5)** | 1.30 | 53.7% | 51.4% | **57.1%** | **59.6%** |

Win rate vs the reference model under the same procedure, judged by groundedness. No reward changes Best-of-N; the hybrid
gives the best Worst-of-N protection (+4.0 points over plain rank at Worst-of-4, 95% CI [1.5, 6.4]), equal to the pure BoN
curve at less than half its KL. Single seed and one beta: at equal KL (noisier 4-answer checkpoints) the advantage over plain
rank is not significant. Full tables: `results/hybrid16/`, `results/hybrid/`.

---

# Earlier pilot: InfAlign-CTRL on QASPER — time-bounded pilot

This folder reproduces a pilot test of **InfAlign-CTRL** (reward calibration → reward transformation → KL-regularised PPO). It asks whether InfAlign-CTRL improves the evidence-groundedness of Best-of-N responses on QASPER.

The research report is [report/REPORT.md](report/REPORT.md), and the full run log is [logs/experiment_log.md](logs/experiment_log.md).

## Layout
| Path | Contents |
|---|---|
| `PLAN.md` | Pre-registered plan (written before any experiment ran) |
| `scripts/common.py` | Paths, prompt template, sampling settings, QASPER F1, abstention / number utilities |
| `scripts/prep_data.py` | Paper-disjoint subset sampling and question-only bge-large retrieval → `data/*.jsonl`, `data/subset_ids.json` |
| `scripts/gen_vllm.py` | Sampling with vLLM (optionally with LoRA); one setting (T=1, top-p=1, ≤128 tokens) for all stages |
| `scripts/label_pairs.py` | Silver groundedness labels (DeBERTa NLI against gold evidence and context) → BT preference pairs |
| `scripts/rm.py`, `scripts/train_rm.py` | Reward model (Qwen2.5-0.5B with a scalar head), Bradley–Terry training and validation |
| `scripts/calibrate.py` | K=32 reference samples per PPO prompt, scored by the RM; sorted cache in `calibration/ref_scores.json` |
| `scripts/ppo.py` | Custom KL-regularised PPO: raw / identity / exp5 / exp10 / **bon / won / hybrid** rewards |
| `scripts/analyze_hybrid.py`, `scripts/hybrid_matched_kl.py` | Best-of-N and Worst-of-N win rates vs reference (exact over subsets), contrasts, equal-KL fit |
| `evaluation16/`, `results/hybrid*/` | 16-answer evaluation and end-semester results |
| `report_endsem/`, `presentation/` | End-semester report (LaTeX) and the updated slides |
| `scripts/score_samples.py` | RM scores and Monte-Carlo KL(π‖π_ref) for evaluation samples |
| `scripts/judge.py` | Independent Qwen2.5-7B claim-level judge (JSON-constrained) |
| `scripts/analyze.py` | Exact Best-of-N expectations, bootstrap CIs, `results/*.csv`, table, plots |
| `slurm/` | Slurm wrappers (1 GPU, 16 CPU, 80G per job) |
| `configs/` | JSON configs for the RM and for each PPO run |
| `logs/` | Experiment log, Slurm logs, PPO per-step logs, `env_info.txt` |
| `evaluation/` | Test samples, scored samples, judge cache |
| `results/` | `results.csv`, `results_all_checkpoints.csv`, `paired_differences.csv`, `comparison_table.md`, `plots/` |
| `scratch/` | Symlink to `/scratch/users/goel/infalign` (models, checkpoints, generations; flushed if unused) |

## Reproduce
All GPU work runs through Slurm on csis_cluster1. The environments are `laama` (torch 2.6, transformers 5.15, PEFT 0.21) and `infalign-vllm` (vLLM 0.10.1.1, transformers 4.56.2); exact versions are in `logs/env_info.txt`.

```bash
bash scripts/download.sh                                    # models + QASPER parquet into scratch
sbatch slurm/run_gpu.sh laama scripts/prep_data.py
sbatch slurm/run_cmds.sh infalign-vllm "python scripts/gen_vllm.py --data data/rm.jsonl --n 8 --seed 11 --out scratch/gen/rmdata_rm.jsonl && python scripts/gen_vllm.py --data data/val.jsonl --n 8 --seed 12 --out scratch/gen/rmdata_val.jsonl"
sbatch slurm/run_cmds.sh laama "python scripts/label_pairs.py --splits rm val && python scripts/train_rm.py"
sbatch slurm/run_cmds.sh infalign-vllm "python scripts/gen_vllm.py --data data/ppo.jsonl --n 32 --seed 21 --out scratch/gen/calib_ppo_K32.jsonl"
sbatch slurm/run_cmds.sh laama "python scripts/calibrate.py"
sbatch slurm/run_cmds.sh laama "python scripts/rm_validate.py"                        # abstention-exploit gate etc.
sbatch slurm/run_cmds.sh laama "python scripts/ppo.py --cond raw --run E1_raw --steps 72 --save_every 12 --lr 1e-5 --beta 0.1"   # likewise identity/E2_identity, exp5/E3_exp5, exp10/E4_exp10 (script defaults lr/beta are the failed-v1 values)
sbatch slurm/eval_pipeline.sh "E2_identity__step_060=scratch/checkpoints/E2_identity/step_060 ..."
sbatch slurm/run_cmds.sh infalign-vllm "python scripts/judge.py --samples evaluation/samples/*.jsonl"
python scripts/analyze.py && python scripts/analyze_extra.py && python scripts/plot_training.py   # in infalign-vllm env (CPU only)
```
The exact commands, job IDs and timings used are recorded in `logs/experiment_log.md`.

## Key results (single-seed pilot; full detail in report/REPORT.md)
- All PPO variants cut judge-verified hallucination at N=1, from 0.435 to 0.26–0.32.
- H1 (calibration vs raw reward) is not supported: E2 ≈ E1.
- H2: at a fixed β, exp(10u) has the best Best-of-4 groundedness (0.823 vs 0.756 for identity) and correctness. But it sits at about 5× the KL, and at matched KL there is no advantage.
- H3 is not supported: Best-of-N adds little groundedness, because the RM barely agrees with the judge within a prompt.
- A first RM was reward-hacked (abstention collapse). That run is documented in `logs/ppo_v1_failed/`.
- `models/` holds the final LoRA adapters (step 72) and the RM v2 used for PPO and selection.
