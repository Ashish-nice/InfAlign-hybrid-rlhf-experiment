#!/bin/bash
# Best-of-N evaluation for a set of policies: sample 4/test prompt (vLLM, LoRA), then RM score + MC KL (HF).
# usage: sbatch eval_pipeline.sh "NAME=ADAPTER_DIR NAME2=ADAPTER_DIR2 ..."   (judge runs separately: judge.py)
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
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Iseconds) specs=$1"
mkdir -p evaluation/samples evaluation/scored
$VL scripts/gen_vllm.py --data data/test.jsonl --n 4 --seed 31 --lora $1 --out "evaluation/samples/{name}.jsonl" || exit 1
for spec in $1; do
  name=${spec%%=*}; path=${spec#*=}
  $LA scripts/score_samples.py --data data/test.jsonl --samples evaluation/samples/$name.jsonl --adapter $path --out evaluation/scored/$name.jsonl || exit 1
done
echo "end=$(date -Iseconds)"
