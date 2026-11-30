"""Training curves for all PPO runs (v2) from logs/ppo/<run>/train_log.jsonl (moving average over 6 steps)."""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import PROJ, read_jsonl
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

COL = {"E1_raw": "#d62728", "E2_identity": "#1f77b4", "E3_exp5": "#9467bd", "E4_exp10": "#2ca02c"}
KEYS = [("calibrated_C", "Calibrated reward C (train)"), ("rm_score", "RM score (train)"), ("kl_seq", "KL per sequence (nats)"),
        ("resp_len", "Response length (tokens)"), ("abstain_rate", "Abstention rate"), ("entropy", "Token entropy"),
        ("clipfrac", "PPO clip fraction"), ("v_loss", "Value loss"), ("p_gn", "Policy grad-norm (pre-clip)")]


def ma(x, w=6):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="valid") if len(x) >= w else x


fig, axes = plt.subplots(3, 3, figsize=(14, 10))
summary = {}
for run in COL:
    p = f"{PROJ}/logs/ppo/{run}/train_log.jsonl"
    if not os.path.exists(p):
        continue
    L = read_jsonl(p)
    if not L:
        continue
    for ax, (k, lab) in zip(axes.flat, KEYS):
        y = ma([d[k] for d in L]); ax.plot(np.arange(len(y)) + 6, y, label=run, color=COL[run]); ax.set_title(lab, fontsize=10)
    summary[run] = dict(steps=len(L), minutes=L[-1]["elapsed_min"], mean_step_s=float(np.mean([d["t_step"] for d in L])),
                        peak_mem_gb=float(max(d["peak_mem_gb"] for d in L)),
                        first12_C=float(np.mean([d["calibrated_C"] for d in L[:12]])), last12_C=float(np.mean([d["calibrated_C"] for d in L[-12:]])),
                        first12_rm=float(np.mean([d["rm_score"] for d in L[:12]])), last12_rm=float(np.mean([d["rm_score"] for d in L[-12:]])),
                        last12_kl=float(np.mean([d["kl_seq"] for d in L[-12:]])), last12_len=float(np.mean([d["resp_len"] for d in L[-12:]])),
                        last12_abstain=float(np.mean([d["abstain_rate"] for d in L[-12:]])))
for ax in axes.flat:
    ax.set_xlabel("PPO step"); ax.grid(alpha=.3)
axes[0, 0].legend(fontsize=8)
fig.tight_layout(); os.makedirs(f"{PROJ}/results/plots", exist_ok=True)
fig.savefig(f"{PROJ}/results/plots/ppo_training_curves.png", dpi=130)
json.dump(summary, open(f"{PROJ}/results/ppo_training_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
