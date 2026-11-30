#!/bin/bash
# Downloads models and QASPER into scratch. Safe to re-run.
set -e
S=/scratch/users/goel/infalign
export HF_HOME=$S/hf
PY=/nfs_home/users/goel/.conda/envs/laama/bin/python
$PY - <<PYEOF
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-1.5B-Instruct","Qwen/Qwen2.5-0.5B-Instruct"]:
    p = snapshot_download(m, local_dir="$S/models/"+m.split("/")[1], allow_patterns=["*.json","*.safetensors","*.txt","LICENSE*","*.model","merges.txt"])
    print("downloaded", m, p)
PYEOF
mkdir -p $S/qasper
for sp in train validation test; do
  curl -sL --fail -o $S/qasper/$sp.parquet "https://huggingface.co/api/datasets/allenai/qasper/parquet/qasper/$sp/0.parquet"
done
ls -la $S/qasper $S/models/*
