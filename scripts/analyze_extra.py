"""Hypothesis-level analyses (test set; all decisions about which contrasts to run were made after seeing that
final checkpoints differ strongly in KL, so these are reported as exploratory/KL-controlled analyses).

1. Matched-KL paired contrasts between checkpoints whose MC KL differs by < 0.15 nats.
2. KL-adjusted comparison: OLS over all checkpoints  G ~ KL + condition  (per N), prompt-cluster bootstrap CIs.
3. H3 difference-in-differences: [cond_a - cond_b](N=4) - [cond_a - cond_b](N=1), paired bootstrap.
4. Selection validity: within-prompt agreement between the RM (selector) and the judge's grounded score.
"""
import json, os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from judge import key, CACHE
from analyze import load_condition, bon_table, ci

RNG = np.random.RandomState(1)
exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/test.jsonl")}
judge = {r["key"]: r for r in read_jsonl(CACHE)}
res = pd.read_csv(f"{PROJ}/results/results_all_checkpoints.csv")
tabs, rows_all = {}, {}
for _, r in res.drop_duplicates(["condition", "step"]).iterrows():
    tag = f"{r.condition}__{'base' if r.step == 0 else f'step_{int(r.step):03d}'}"
    rows = load_condition(f"{PROJ}/evaluation/scored/{tag}.jsonl", exs, judge)
    rows_all[(r.condition, int(r.step))] = rows
    for n in [1, 2, 4]:
        tabs[(r.condition, int(r.step), n)] = bon_table(rows, exs, n)
out = {}

# 1. matched-KL contrasts
kl = res[res.N == 1].set_index(["condition", "step"]).kl_mc
pairs = []
for (a, sa), (b, sb) in itertools.combinations(kl.index, 2):
    if a != b and a != "E0_ref" and b != "E0_ref" and abs(kl[(a, sa)] - kl[(b, sb)]) < 0.15:
        pairs.append(((a, sa), (b, sb)))
mk = []
for (A, B) in pairs:
    for n in [1, 4]:
        ta, tb = tabs[(*A, n)], tabs[(*B, n)]
        for m in ["G", "H", "Cj"]:
            mu, lo, hi = ci((ta[m] - tb.loc[ta.index][m]).values)
            mk.append(dict(a=f"{A[0]}@{A[1]}", kl_a=round(kl[A], 3), b=f"{B[0]}@{B[1]}", kl_b=round(kl[B], 3), N=n, metric=m,
                           diff=mu, lo=lo, hi=hi))
mk = pd.DataFrame(mk)
mk.to_csv(f"{PROJ}/results/matched_kl_contrasts.csv", index=False)

# 2. KL-adjusted OLS with prompt-cluster bootstrap
conds = ["E1_raw", "E2_identity", "E3_exp5", "E4_exp10"]
qids = sorted(exs)
reg = {}
for n in [1, 4]:
    keys = [k for k in tabs if k[2] == n and k[0] != "E0_ref"]
    M = {k: tabs[k].loc[qids] for k in keys}

    def fit(idx):
        X, y = [], []
        for k in keys:
            g = M[k].G.values[idx].mean(); klv = M[k].kl.values[idx].mean()
            X.append([1.0, klv] + [1.0 if k[0] == c else 0.0 for c in conds[1:]]); y.append(g)
        return np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    full = fit(np.arange(len(qids)))
    bs = np.array([fit(RNG.randint(0, len(qids), len(qids))) for _ in range(1000)])
    names = ["intercept", "slope_per_nat_KL"] + [f"{c}_minus_E1_raw_at_equal_KL" for c in conds[1:]]
    reg[f"N={n}"] = {nm: dict(est=float(full[i]), lo=float(np.percentile(bs[:, i], 2.5)), hi=float(np.percentile(bs[:, i], 97.5)))
                     for i, nm in enumerate(names)}
    e2 = bs[:, 3] - bs[:, 2]; e3 = bs[:, 4] - bs[:, 2]
    reg[f"N={n}"]["E3_minus_E2_at_equal_KL"] = dict(est=float(full[3] - full[2]), lo=float(np.percentile(e2, 2.5)), hi=float(np.percentile(e2, 97.5)))
    reg[f"N={n}"]["E4_minus_E2_at_equal_KL"] = dict(est=float(full[4] - full[2]), lo=float(np.percentile(e3, 2.5)), hi=float(np.percentile(e3, 97.5)))
out["kl_adjusted_regression_grounded"] = reg

# 3. H3 diff-in-diff and BoN gains (final checkpoints, plus matched-KL pair)
final = {c: int(res[res.condition == c].step.max()) for c in res.condition.unique()}
did = []
def dd(a, b, m="G"):
    A1, A4 = tabs[(*a, 1)], tabs[(*a, 4)]; B1, B4 = tabs[(*b, 1)], tabs[(*b, 4)]
    x = ((A4[m] - B4.loc[A4.index][m]) - (A1[m] - B1.loc[A1.index][m])).values
    return ci(x)
for a, b in [("E4_exp10", "E2_identity"), ("E3_exp5", "E2_identity"), ("E2_identity", "E1_raw"), ("E4_exp10", "E0_ref"), ("E2_identity", "E0_ref")]:
    for m in ["G", "H", "Cj"]:
        mu, lo, hi = dd((a, final[a]), (b, final[b]), m)
        did.append(dict(a=a, b=b, metric=m, did_N4_minus_N1=mu, lo=lo, hi=hi))
mu, lo, hi = dd(("E4_exp10", 12), ("E3_exp5", 72))
did.append(dict(a="E4_exp10@12", b="E3_exp5@72 (matched KL)", metric="G", did_N4_minus_N1=mu, lo=lo, hi=hi))
gains = []
for c in final:
    for m in ["G", "H", "Cj", "RM"]:
        T1, T4 = tabs[(c, final[c], 1)], tabs[(c, final[c], 4)]
        mu, lo, hi = ci((T4[m] - T1.loc[T4.index][m]).values)
        gains.append(dict(condition=c, step=final[c], metric=m, bon4_minus_bon1=mu, lo=lo, hi=hi))
pd.DataFrame(did).to_csv(f"{PROJ}/results/h3_diff_in_diff.csv", index=False)
pd.DataFrame(gains).to_csv(f"{PROJ}/results/bon_gains.csv", index=False)

# 4. selection validity: within-prompt Spearman(RM, judge G) and P(RM-best has max G)
sv = {}
for c in final:
    rows = rows_all[(c, final[c])]
    rhos, top = [], []
    for q, r in rows.items():
        rm = [x["RM"] for x in r["metrics"]]; g = [x["G"] for x in r["metrics"]]
        if len(set(g)) > 1 and len(set(rm)) > 1:
            rhos.append(spearmanr(rm, g).correlation)
        top.append(float(g[0] >= max(g) - 1e-9))   # metrics are sorted by RM descending
    sv[c] = dict(mean_within_prompt_spearman_RM_vs_G=float(np.nanmean(rhos)), n_prompts_with_variation=len(rhos),
                 frac_RM_top_is_judge_top=float(np.mean(top)))
out["selection_validity"] = sv
json.dump(out, open(f"{PROJ}/results/extra_analyses.json", "w"), indent=1)

pd.set_option("display.width", 220)
print("== matched-KL contrasts (G, N=1/4)"); print(mk[mk.metric == "G"].round(3).to_string(index=False))
print("== KL-adjusted regression"); print(json.dumps(reg, indent=1))
print("== H3 diff-in-diff"); print(pd.DataFrame(did).round(3).to_string(index=False))
print("== BoN gains"); print(pd.DataFrame(gains).round(3).to_string(index=False))
print("== selection validity"); print(json.dumps(sv, indent=1))
