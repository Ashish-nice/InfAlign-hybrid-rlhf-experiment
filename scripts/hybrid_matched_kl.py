"""Matched-KL comparisons for the hybrid experiment (4-answer evaluation, all checkpoints).

With one beta, each reward curve drifts a different distance from the reference (KL), and win rates rise with KL.
For each pair of conditions we compare the checkpoints whose test KL is closest (|dKL| <= 0.35 nats), with paired
bootstrap CIs over the 120 test questions, and fit win rate ~ KL + condition over all checkpoints.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(__file__))
import analyze_hybrid as A
from common import *
from judge import CACHE


def main():
    exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/test.jsonl")}
    judge = {r["key"]: r for r in read_jsonl(CACHE)}
    import glob
    pols = {}
    for f in sorted(glob.glob(f"{PROJ}/evaluation/scored/*.jsonl")):
        tag = os.path.basename(f)[:-6]; cond, ck = tag.split("__")
        pols[(cond, 0 if ck == "base" else int(ck.split("_")[1]))] = A.load(f, exs, judge)
    ref = pols[("E0_ref", 0)]
    rng = np.random.RandomState(1)
    conds = ["E2_identity", "E5_hybrid", "E6_bon8", "E7_won8", "E3_exp5", "E4_exp10", "E1_raw"]
    tabs = {}
    for (c, s), pol in pols.items():
        if c in conds:
            for proc in ["best", "worst"]:
                tabs[(c, s, proc)] = A.per_prompt(pol, ref, 4, proc, "rm")
    kl = {(c, s): float(tabs[(c, s, "best")].kl.mean()) for (c, s, p) in tabs if p == "best"}
    rows = []
    pairs = [("E5_hybrid", "E2_identity"), ("E5_hybrid", "E6_bon8"), ("E5_hybrid", "E7_won8"), ("E6_bon8", "E2_identity"),
             ("E5_hybrid", "E3_exp5")]
    for a, b in pairs:
        cands = [(abs(kl[(a, sa)] - kl[(b, sb)]), sa, sb) for (ca, sa) in kl if ca == a for (cb, sb) in kl if cb == b]
        cands = sorted(x for x in cands if x[0] <= 0.35)[:2]
        for dk, sa, sb in cands:
            for proc in ["best", "worst"]:
                d = (tabs[(a, sa, proc)].win - tabs[(b, sb, proc)].win).values
                mu, lo, hi = A.boot(d, rng)
                rows.append(dict(a=f"{a}@{sa}", kl_a=round(kl[(a, sa)], 3), b=f"{b}@{sb}", kl_b=round(kl[(b, sb)], 3),
                                 procedure=proc, N=4, diff_winrate=mu, lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    os.makedirs(f"{PROJ}/results/hybrid", exist_ok=True)
    out.to_csv(f"{PROJ}/results/hybrid/matched_kl.csv", index=False)
    # OLS: per-checkpoint win rate ~ KL + condition (E2 baseline), over the 4 conditions of the hybrid study
    fit = {}
    sub = ["E2_identity", "E5_hybrid", "E6_bon8", "E7_won8"]
    for proc in ["best", "worst"]:
        keys = [(c, s) for (c, s) in kl if c in sub]
        X = np.array([[1.0, kl[k]] + [1.0 * (k[0] == c) for c in sub[1:]] for k in keys])
        # prompt bootstrap of the whole fit
        W = np.stack([tabs[(k[0], k[1], proc)].win.reindex(sorted(ref)).values for k in keys])   # checkpoints x prompts
        def coef(idx):
            y = W[:, idx].mean(1)
            return np.linalg.lstsq(X, y, rcond=None)[0]
        est = coef(np.arange(W.shape[1]))
        bs = np.array([coef(rng.randint(0, W.shape[1], W.shape[1])) for _ in range(1000)])
        names = ["intercept", "slope_per_nat"] + [f"{c}_minus_E2_at_equal_KL" for c in sub[1:]]
        fit[proc] = {n: dict(est=float(e), lo=float(np.percentile(bs[:, i], 2.5)), hi=float(np.percentile(bs[:, i], 97.5)))
                     for i, (n, e) in enumerate(zip(names, est))}
    json.dump(dict(kl={f"{c}@{s}": v for (c, s), v in sorted(kl.items())}, fit=fit),
              open(f"{PROJ}/results/hybrid/kl_adjusted_fit.json", "w"), indent=1)
    print(out.round(3).to_string())
    print(json.dumps(fit, indent=1))


if __name__ == "__main__":
    main()
