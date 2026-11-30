#!/bin/bash
# 1-GPU wrapper running a command string: sbatch run_cmds.sh <env> "<cmd1> && <cmd2>"
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100-80gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs_home/users/goel/experiments/InfAlign_with_BoN/logs/slurm/%x_%j.out
ENV=$1; shift
# Login shell sets a soft 8GB virtual-memory ulimit that jobs inherit; CUDA/mmap need more address space.
# Physical memory is still capped by the Slurm cgroup (--mem).
ulimit -Sv unlimited
export HF_HOME=/scratch/users/goel/infalign/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TRL_EXPERIMENTAL_SILENCE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
cd /nfs_home/users/goel/experiments/InfAlign_with_BoN
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES start=$(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader -i $CUDA_VISIBLE_DEVICES 2>/dev/null
export PATH=/nfs_home/users/goel/.conda/envs/$ENV/bin:$PATH
bash -c "$*"
rc=$?; echo "end=$(date -Iseconds) rc=$rc"; exit $rc
