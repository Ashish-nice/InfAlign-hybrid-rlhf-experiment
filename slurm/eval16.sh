#!/bin/bash
# Larger evaluation for the end-semester comparison: 16 answers per test question (seed 41, independent of the
# 4-answer evaluation, seed 31) for the reference and the FINAL checkpoints of plain rank, hybrid, BoN-8, WoN-8;
# RM scores + MC KL, then the 7B judge. Output in evaluation16/.
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100-80gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=/nfs_home/users/goel/experiments/InfAlign_with_BoN/logs/slurm/%x_%j.out
ulimit -Sv unlimited
export HF_HOME=/scratch/users/goel/infalign/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
cd /nfs_home/users/goel/experiments/InfAlign_with_BoN
VL=/nfs_home/users/goel/.conda/envs/infalign-vllm/bin/python; LA=/nfs_home/users/goel/.conda/envs/laama/bin/python
C=/scratch/users/goel/infalign/checkpoints
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Iseconds)"
mkdir -p evaluation16/samples evaluation16/scored
SPECS="E2_identity__step_072=$C/E2_identity/step_072 E5_hybrid__step_072=$C/E5_hybrid/step_072 E6_bon8__step_072=$C/E6_bon8/step_072 E7_won8__step_072=$C/E7_won8/step_072"
$VL scripts/gen_vllm.py --data data/test.jsonl --n 16 --seed 41 --out evaluation16/samples/E0_ref__base.jsonl || exit 1
$VL scripts/gen_vllm.py --data data/test.jsonl --n 16 --seed 41 --lora $SPECS --out "evaluation16/samples/{name}.jsonl" || exit 1
$LA scripts/score_samples.py --data data/test.jsonl --samples evaluation16/samples/E0_ref__base.jsonl --out evaluation16/scored/E0_ref__base.jsonl || exit 1
for spec in $SPECS; do
  name=${spec%%=*}; path=${spec#*=}
  $LA scripts/score_samples.py --data data/test.jsonl --samples evaluation16/samples/$name.jsonl --adapter $path --out evaluation16/scored/$name.jsonl || exit 1
done
$VL scripts/judge.py --samples evaluation16/samples/*.jsonl || exit 1
echo "end=$(date -Iseconds)"
