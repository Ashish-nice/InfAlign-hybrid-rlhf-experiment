"""Best-of-N analysis, results CSV, comparison table and plots.

For each policy we have 4 samples per test prompt with RM scores and judge labels. Best-of-n (n=1,2,4) is the
EXACT expectation over all size-n subsets of the 4 samples of the metric of the RM-argmax sample:
with samples sorted by RM score (descending; ties broken by sample index), the j-th (0-based) is selected with
probability C(3-j, n-1) / C(4, n). Selection uses only the frozen training RM, never gold data or the judge.

Per-sample metrics (judge = Qwen2.5-7B, independent of the RM):
  G   grounded score   = fraction of the answer's claims labelled SUPPORTED (abstentions / claim-free answers = 1)
  H   hallucination    = 1 if any claim is UNSUPPORTED or CONTRADICTED
  Cj  judge correctness (1 / 0.5 / 0), F1 = QASPER token F1 (max over annotators), A = abstains
"""
import json, math, os, sys, glob
from math import comb
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from judge import key, CACHE

NS = [1, 2, 4]
RNG = np.random.RandomState(0)
NAMES = {"E0_ref": "E0 reference", "E1_raw": "E1 PPO raw RM", "E2_identity": "E2 CTRL identity",
         "E3_exp5": "E3 CTRL exp(5u)", "E4_exp10": "E4 CTRL exp(10u)"}


def bon_weights(k, n):
    return np.array([comb(k - 1 - j, n - 1) / comb(k, n) for j in range(k)])


def per_sample(s, j, ex):
    G = 1.0 if j["supported_frac"] is None else j["supported_frac"]
    return dict(G=G, H=float(j["has_unsupported"]), Cj=j["judge_correct"], F1=answer_f1(s["response"], ex["gold_answers"]),
                A=float(j["abstain"]), RM=s["rm_score"], nclaims=j["n_claims"], words=len(s["response"].split()))


def load_condition(path, exs, judge):
    S = read_jsonl(path)
    by_q = {}
    for s in S:
        by_q.setdefault(s["qid"], []).append(s)
    rows = {}
    for q, ss in by_q.items():
        ss = sorted(ss, key=lambda s: (-s["rm_score"], s["sample"]))
        rows[q] = dict(metrics=[per_sample(s, judge[key(q, s["response"])], exs[q]) for s in ss],
                       kl=float(np.mean([s["logp_policy"] - s["logp_ref"] for s in ss])))
    return rows


def bon_table(rows, exs, n):
    """Per-prompt expected BoN-n metrics."""
    out = {}
    for q, r in rows.items():
        k = len(r["metrics"]); w = bon_weights(k, n)
        out[q] = {m: float(sum(wi * x[m] for wi, x in zip(w, r["metrics"]))) for m in r["metrics"][0]}
        out[q]["kl"] = r["kl"]
        out[q]["unans"] = exs[q]["unanswerable"]
    return pd.DataFrame.from_dict(out, orient="index")


def ci(x, B=2000):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    bs = x[RNG.randint(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/test.jsonl")}
    judge = {r["key"]: r for r in read_jsonl(CACHE)}
    files = sorted(glob.glob(f"{PROJ}/evaluation/scored/*.jsonl"))
    recs, tabs = [], {}
    for f in files:
        tag = os.path.basename(f)[:-6]           # e.g. E2_identity__step_060
        cond, ck = tag.split("__")
        try:
            rows = load_condition(f, exs, judge)
        except KeyError as e:
            print("missing judge result for", tag, e); continue
        step = 0 if ck == "base" else int(ck.split("_")[1])
        for n in NS:
            df = bon_table(rows, exs, n)
            tabs[(cond, step, n)] = df
            ans, un = df[~df.unans], df[df.unans]
            rec = dict(condition=cond, name=NAMES.get(cond, cond), step=step, N=n, n_prompts=len(df),
                       kl_mc=float(df.kl.mean()))
            for m, lab in [("G", "grounded"), ("H", "halluc_rate"), ("Cj", "judge_correct"), ("F1", "f1"), ("RM", "rm_score"),
                           ("A", "abstain_rate"), ("words", "words"), ("nclaims", "n_claims")]:
                mu, lo, hi = ci(df[m])
                rec[lab], rec[lab + "_lo"], rec[lab + "_hi"] = mu, lo, hi
            rec["grounded_answerable"] = float(ans.G.mean()); rec["grounded_unanswerable"] = float(un.G.mean())
            rec["correct_answerable"] = float(ans.Cj.mean()); rec["f1_answerable"] = float(ans.F1.mean())
            rec["abstain_on_unanswerable"] = float(un.A.mean()); rec["false_abstain_on_answerable"] = float(ans.A.mean())
            rec["halluc_answerable"] = float(ans.H.mean())
            recs.append(rec)
    res = pd.DataFrame(recs).sort_values(["condition", "step", "N"])
    # win rate vs reference at the same N (per-prompt expected grounded score; tie = 0.5)
    wr = []
    for _, r in res.iterrows():
        ref = tabs.get(("E0_ref", 0, r.N))
        cur = tabs[(r.condition, r.step, r.N)]
        if ref is None:
            wr.append(np.nan); continue
        d = (cur.G - ref.loc[cur.index].G).values
        wr.append(float(np.mean(np.where(d > 1e-9, 1.0, np.where(d < -1e-9, 0.0, 0.5)))))
    res["winrate_G_vs_ref_sameN"] = wr
    os.makedirs(f"{PROJ}/results/plots", exist_ok=True)
    res.to_csv(f"{PROJ}/results/results_all_checkpoints.csv", index=False)
    final = res.loc[res.groupby(["condition", "N"]).step.idxmax()]
    final.to_csv(f"{PROJ}/results/results.csv", index=False)

    # comparison table (final checkpoints)
    lines = ["| Condition | KL | N | Grounded (95% CI) | Halluc. rate | Judge correct | F1 | Abstain@unans | False abstain@ans | RM score | Win vs ref |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in final.iterrows():
        lines.append(f"| {r['name']} | {r.kl_mc:.2f} | {r.N} | {r.grounded:.3f} [{r.grounded_lo:.3f}, {r.grounded_hi:.3f}] | "
                     f"{r.halluc_rate:.3f} | {r.judge_correct:.3f} | {r.f1:.3f} | {r.abstain_on_unanswerable:.2f} | "
                     f"{r.false_abstain_on_answerable:.2f} | {r.rm_score:.2f} | {r.winrate_G_vs_ref_sameN:.3f} |")
    open(f"{PROJ}/results/comparison_table.md", "w").write("\n".join(lines) + "\n")

    # paired bootstrap of differences at the final checkpoint (key contrasts)
    contrasts = [("E2_identity", "E1_raw"), ("E4_exp10", "E2_identity"), ("E3_exp5", "E2_identity"),
                 ("E1_raw", "E0_ref"), ("E2_identity", "E0_ref"), ("E4_exp10", "E0_ref")]
    last = {c: int(final[final.condition == c].step.max()) for c in final.condition.unique()}
    dl = []
    for a, b in contrasts:
        if a not in last or b not in last:
            continue
        for n in NS:
            A, B = tabs[(a, last[a], n)], tabs[(b, last[b], n)]
            idx = A.index.intersection(B.index)
            for m in ["G", "H", "Cj", "F1"]:
                mu, lo, hi = ci((A.loc[idx, m] - B.loc[idx, m]).values)
                dl.append(dict(a=a, b=b, N=n, metric=m, diff=mu, lo=lo, hi=hi))
    pd.DataFrame(dl).to_csv(f"{PROJ}/results/paired_differences.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    colors = {"E0_ref": "#555555", "E1_raw": "#d62728", "E2_identity": "#1f77b4", "E3_exp5": "#9467bd", "E4_exp10": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, n in zip(axes, [4, 1]):
        for c in sorted(res.condition.unique()):
            d = res[(res.condition == c) & (res.N == n)].sort_values("step")
            if c != "E0_ref":
                ref = res[(res.condition == "E0_ref") & (res.N == n)]
                d = pd.concat([ref, d])
            ax.errorbar(d.kl_mc, d.grounded, yerr=[d.grounded - d.grounded_lo, d.grounded_hi - d.grounded], marker="o",
                        capsize=2, label=NAMES.get(c, c), color=colors.get(c))
        ax.set_xlabel("KL(π || π_ref) on test prompts (nats, MC estimate)"); ax.set_ylabel("Grounded score (judge)")
        ax.set_title(f"Best-of-{n}: groundedness vs KL (checkpoints)"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{PROJ}/results/plots/bon_groundedness_vs_kl.png", dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (m, lab) in zip(axes, [("grounded", "Grounded score (judge)"), ("halluc_rate", "Hallucination rate (judge)"),
                                   ("judge_correct", "Answer correctness (judge)")]):
        for c in sorted(final.condition.unique()):
            d = final[final.condition == c].sort_values("N")
            ax.errorbar(d.N, d[m], yerr=[d[m] - d[m + "_lo"], d[m + "_hi"] - d[m]], marker="o", capsize=2,
                        label=NAMES.get(c, c), color=colors.get(c))
        ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels(NS); ax.set_xlabel("N (Best-of-N, RM-selected)")
        ax.set_ylabel(lab); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{PROJ}/results/plots/groundedness_vs_N.png", dpi=150)
    print(open(f"{PROJ}/results/comparison_table.md").read())
    print(pd.DataFrame(dl).round(3).to_string())


if __name__ == "__main__":
    main()
