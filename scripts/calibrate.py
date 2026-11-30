"""Score the K cached reference samples per PPO prompt with the frozen RM and store the sorted scores.

Output calibration/ref_scores.json: {scores: {qid: sorted list of K RM scores}, global_mean, global_std, K, ...}
The calibrated reward of any response y is then C(x,y) = (#{z: r(z) < r(y)} + 0.5 #{z: r(z) = r(y)}) / K
computed with np.searchsorted (see ppo.RewardFn). Nothing is regenerated during PPO.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from rm import RewardScorer


def main():
    t0 = time.time()
    exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/ppo.jsonl")}
    samples = read_jsonl(f"{SCR}/gen/calib_ppo_K32.jsonl")
    rm = RewardScorer()
    scores = rm.score([exs[s["qid"]] for s in samples], [s["response"] for s in samples], bs=48)
    by_q = {}
    for s, r in zip(samples, scores):
        s["rm_score"] = r
        by_q.setdefault(s["qid"], []).append(r)
    write_jsonl(f"{SCR}/gen/calib_ppo_K32_scored.jsonl", samples)
    allv = np.array(scores)
    K = min(len(v) for v in by_q.values())
    ties = np.mean([len(v) - len(set(np.round(v, 6))) for v in by_q.values()])
    out = dict(K=K, n_prompts=len(by_q), global_mean=float(allv.mean()), global_std=float(allv.std()),
               mean_within_prompt_std=float(np.mean([np.std(v) for v in by_q.values()])),
               mean_tied_values_per_prompt=float(ties),
               abstain_rate=float(np.mean([is_abstain(s["response"]) for s in samples])),
               scores={q: sorted(v) for q, v in by_q.items()})
    os.makedirs(f"{PROJ}/calibration", exist_ok=True)
    json.dump(out, open(f"{PROJ}/calibration/ref_scores.json", "w"))
    log(f"calibration: K={K}, {len(by_q)} prompts, {len(samples)} samples scored in {time.time()-t0:.0f}s; "
        f"global mean={out['global_mean']:.3f} std={out['global_std']:.3f}, within-prompt std={out['mean_within_prompt_std']:.3f}, "
        f"ties/prompt={ties:.2f}, ref abstain rate={out['abstain_rate']:.3f}", "calib")


if __name__ == "__main__":
    main()
