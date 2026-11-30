#!/bin/bash
# Two PPO runs sharing ONE GPU (each peaks at ~21 GB of 80 GB), to stay within the 2-GPU per-user limit.
# usage: sbatch run_pair.sh "<args for run 1>" "<args for run 2>"
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100-80gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=03:30:00
#SBATCH --output=/nfs_home/users/goel/experiments/InfAlign_with_BoN/logs/slurm/%x_%j.out
ulimit -Sv unlimited
export HF_HOME=/scratch/users/goel/infalign/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
cd /nfs_home/users/goel/experiments/InfAlign_with_BoN
PY=/nfs_home/users/goel/.conda/envs/laama/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$CUDA_VISIBLE_DEVICES start=$(date -Iseconds)"
$PY scripts/ppo.py $1 > logs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_a.out 2>&1 &
P1=$!
sleep 60
$PY scripts/ppo.py $2 > logs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_b.out 2>&1 &
P2=$!
wait $P1; r1=$?; wait $P2; r2=$?
echo "end=$(date -Iseconds) rc1=$r1 rc2=$r2"; exit $(( r1 | r2 ))
