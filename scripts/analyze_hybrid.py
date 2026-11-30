"""End-semester analysis: Best-of-N AND Worst-of-N for the InfAlign hybrid reward on QASPER.

For every policy/checkpoint we have 4 samples per test prompt with RM scores and independent judge labels.
Selection procedures (exact expectations over all size-n subsets of the 4 samples):
  BoN-n (RM):  the RM-argmax of n samples   -- what a deployed Best-of-N system shows a user
  WoN-n (RM):  the RM-argmin of n samples   -- the worst answer an adversary resampling n times can surface,
               as ranked by the same reward model (the procedure the WoN / hybrid rewards are shaped for)
  BoN-n / WoN-n (oracle): pick by the judge's grounded score instead (the "true quality" selection used in
               the presentation's simulation); reported as a secondary check.
Main metric (as in the presentation and the InfAlign paper): WIN RATE against the reference policy under the
same procedure, judged by the grounded score G (fraction of supported claims): for each prompt,
  W = sum_i sum_j p_i q_j [ 1{G_i > G_j} + 0.5 * 1{G_i = G_j} ],
with p, q the exact output distributions of the procedure over the policy's and the reference's 4 samples.
Also reported: grounded score and hallucination rate of the selected answer, KL, and paired-bootstrap CIs.
"""
import json, os, sys, glob
from math import comb
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from judge import key, CACHE

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--scored", default="evaluation/scored", help="dir of scored samples (4 per prompt by default)")
_ap.add_argument("--out", default="results/hybrid")
_ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4])
_A = _ap.parse_args()
OUT = f"{PROJ}/{_A.out}"
SCORED = f"{PROJ}/{_A.scored}"
NS = _A.ns
B = 2000
NAMES = {"E0_ref": "Reference (no RL)", "E1_raw": "Raw reward", "E2_identity": "Plain rank (identity)",
         "E3_exp5": "exp(5u)", "E4_exp10": "exp(10u)", "E5_hybrid": "Hybrid (alpha=0.5)",
         "E6_bon8": "BoN curve (t=8)", "E7_won8": "WoN curve (t=8)"}
MAIN = ["E2_identity", "E6_bon8", "E7_won8", "E5_hybrid"]


def weights(k, n):
    """P(the j-th best of k sorted samples is the best of a random size-n subset)."""
    return np.array([comb(k - 1 - j, n - 1) / comb(k, n) for j in range(k)])


def load(path, exs, judge):
    by_q = {}
    for s in read_jsonl(path):
        by_q.setdefault(s["qid"], []).append(s)
    out = {}
    for q, ss in by_q.items():
        ss = sorted(ss, key=lambda s: s["sample"])
        G, H = [], []
        for s in ss:
            j = judge[key(q, s["response"])]
            G.append(1.0 if j["supported_frac"] is None else j["supported_frac"]); H.append(float(j["has_unsupported"]))
        out[q] = dict(G=np.array(G), H=np.array(H), RM=np.array([s["rm_score"] for s in ss]),
                      kl=float(np.mean([s["logp_policy"] - s["logp_ref"] for s in ss])), unans=exs[q]["unanswerable"])
    return out


def dist(r, n, proc, sel):
    """Exact output distribution (prob per sample index) of procedure proc in {best, worst} selected by sel."""
    k = len(r["G"])
    if sel == "rm":
        # stable tie-break by sample index; best = descending RM, worst = ascending RM
        order = sorted(range(k), key=lambda i: (-r["RM"][i], i)) if proc == "best" else \
            sorted(range(k), key=lambda i: (r["RM"][i], i))
    else:
        order = sorted(range(k), key=lambda i: (-r["G"][i], i)) if proc == "best" else \
            sorted(range(k), key=lambda i: (r["G"][i], i))
    p = np.zeros(k); p[order] = weights(k, n)
    return p


def win(Gp, p, Gq, q):
    d = Gp[:, None] - Gq[None, :]
    s = np.where(d > 1e-9, 1.0, np.where(d < -1e-9, 0.0, 0.5))
    return float(p @ s @ q)


def per_prompt(pol, ref, n, proc, sel):
    rows = {}
    for qid, r in pol.items():
        p = dist(r, n, proc, sel); rr = ref[qid]; q = dist(rr, n, proc, sel)
        rows[qid] = dict(win=win(r["G"], p, rr["G"], q), G=float(p @ r["G"]), H=float(p @ r["H"]), kl=r["kl"])
    return pd.DataFrame.from_dict(rows, orient="index")


def boot(x, rng):
    x = np.asarray(x, float)
    bs = x[rng.randint(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    os.makedirs(f"{OUT}/plots", exist_ok=True)
    exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/test.jsonl")}
    judge = {r["key"]: r for r in read_jsonl(CACHE)}
    pols = {}
    for f in sorted(glob.glob(f"{SCORED}/*.jsonl")):
        tag = os.path.basename(f)[:-6]; cond, ck = tag.split("__")
        step = 0 if ck == "base" else int(ck.split("_")[1])
        try:
            pols[(cond, step)] = load(f, exs, judge)
        except KeyError as e:
            print("missing judge label for", tag, "-> skipped"); continue
    ref = pols[("E0_ref", 0)]
    rng = np.random.RandomState(0)
    recs, tabs = [], {}
    for (cond, step), pol in sorted(pols.items()):
        for sel in ["rm", "oracle"]:
            for n in NS:
                for proc in ["best", "worst"]:
                    df = per_prompt(pol, ref, n, proc, sel)
                    tabs[(cond, step, sel, n, proc)] = df
                    rec = dict(condition=cond, name=NAMES.get(cond, cond), step=step, select=sel, N=n, procedure=proc,
                               kl=float(df.kl.mean()))
                    for m, lab in [("win", "winrate"), ("G", "grounded"), ("H", "halluc_rate")]:
                        rec[lab], rec[lab + "_lo"], rec[lab + "_hi"] = boot(df[m], rng)
                    recs.append(rec)
    res = pd.DataFrame(recs)
    res.to_csv(f"{OUT}/hybrid_all_checkpoints.csv", index=False)
    last = res.groupby("condition").step.max().to_dict()
    final = res[res.apply(lambda r: r.step == last[r.condition], axis=1)]
    final.to_csv(f"{OUT}/hybrid_final.csv", index=False)

    # headline table: final checkpoints, N=1 and N=4, RM selection and oracle selection
    def tab(sel):
        lines = [f"Selection by {'the reward model' if sel == 'rm' else 'the judge (oracle)'}; win rate vs reference under the same procedure (%), final checkpoints",
                 "", "| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |",
                 "|---|---|---|---|---|---|---|---|"]
        for c in ["E0_ref", "E1_raw", "E2_identity", "E3_exp5", "E4_exp10", "E6_bon8", "E7_won8", "E5_hybrid"]:
            if c not in last:
                continue
            g = {(r.N, r.procedure): r for r in final[(final.condition == c) & (final["select"] == sel)].itertuples()}
            lines.append(f"| {NAMES[c]} | {g[(1, 'best')].kl:.2f} | {100 * g[(1, 'best')].winrate:.1f} | "
                         f"{100 * g[(4, 'best')].winrate:.1f} | {100 * g[(4, 'worst')].winrate:.1f} | "
                         f"{g[(4, 'best')].grounded:.3f} | {g[(4, 'worst')].grounded:.3f} | {g[(4, 'worst')].halluc_rate:.3f} |")
        return "\n".join(lines)
    md = tab("rm") + "\n\n" + tab("oracle") + "\n"
    for nbig in [n for n in NS if n > 4]:
        lines = ["", f"Selection by the reward model, N = {nbig}: win rate vs reference (%) / grounded score of the selected answer", "",
                 f"| Reward | KL | Best-of-{nbig} | Worst-of-{nbig} | Grounded BoN | Grounded WoN | Halluc. WoN |", "|---|---|---|---|---|---|---|"]
        for c in ["E0_ref", "E2_identity", "E6_bon8", "E7_won8", "E5_hybrid"]:
            if c not in last:
                continue
            g = {(r.N, r.procedure): r for r in final[(final.condition == c) & (final["select"] == "rm")].itertuples()}
            lines.append(f"| {NAMES[c]} | {g[(nbig, 'best')].kl:.2f} | {100 * g[(nbig, 'best')].winrate:.1f} | {100 * g[(nbig, 'worst')].winrate:.1f} | "
                         f"{g[(nbig, 'best')].grounded:.3f} | {g[(nbig, 'worst')].grounded:.3f} | {g[(nbig, 'worst')].halluc_rate:.3f} |")
        md += "\n".join(lines) + "\n"

    # paired contrasts at final checkpoints (difference of per-prompt win rates, in points)
    con = []
    pairs = [("E5_hybrid", "E6_bon8"), ("E5_hybrid", "E2_identity"), ("E5_hybrid", "E7_won8"), ("E6_bon8", "E2_identity"),
             ("E7_won8", "E2_identity"), ("E6_bon8", "E7_won8"), ("E2_identity", "E1_raw")]
    for a, b in pairs:
        if a not in last or b not in last:
            continue
        for sel in ["rm", "oracle"]:
            for n in sorted(set([1, 4] + [x for x in NS if x > 4])):
                for proc in (["best"] if n == 1 else ["best", "worst"]):
                    A, Bt = tabs[(a, last[a], sel, n, proc)], tabs[(b, last[b], sel, n, proc)]
                    idx = A.index.intersection(Bt.index)
                    for m in ["win", "G", "H"]:
                        mu, lo, hi = boot((A.loc[idx, m] - Bt.loc[idx, m]).values, rng)
                        con.append(dict(a=a, b=b, select=sel, N=n, procedure=proc, metric=m, diff=mu, lo=lo, hi=hi))
    con = pd.DataFrame(con); con.to_csv(f"{OUT}/hybrid_contrasts.csv", index=False)

    # presentation-style summaries: share of BoN gain kept, share of the WoN gap recovered, weighted score, break-even w
    summ = {}
    if all(c in last for c in MAIN):
        for sel in ["rm", "oracle"]:
            g = {c: final[(final.condition == c) & (final["select"] == sel) & (final.N == 4)].set_index("procedure").winrate
                 for c in MAIN}
            hyb_b, bon_b, pl_b = g["E5_hybrid"]["best"], g["E6_bon8"]["best"], g["E2_identity"]["best"]
            hyb_w, bon_w, pl_w = g["E5_hybrid"]["worst"], g["E6_bon8"]["worst"], g["E2_identity"]["worst"]
            s = dict(bon_gain_kept=(hyb_b - .5) / (bon_b - .5) if bon_b != .5 else None,
                     won_gap_recovered=(hyb_w - bon_w) / (pl_w - bon_w) if pl_w != bon_w else None)
            # weighted score w*BoN4 + (1-w)*WoN4 and break-even w vs plain rank / vs pure BoN curve
            for other in ["E2_identity", "E6_bon8", "E7_won8"]:
                db, dw = hyb_b - g[other]["best"], hyb_w - g[other]["worst"]
                be = dw / (dw - db) if (dw - db) != 0 else None   # w where w*db + (1-w)*dw = 0
                s[f"score_w0.5_hybrid_minus_{other}"] = 0.5 * db + 0.5 * dw
                s[f"break_even_w_vs_{other}"] = be
                s[f"hybrid_minus_{other}_BoN4"] = db; s[f"hybrid_minus_{other}_WoN4"] = dw
            # paired CI on the equal-weight score difference vs plain rank
            for other in ["E2_identity", "E6_bon8"]:
                A1, A2 = tabs[("E5_hybrid", last["E5_hybrid"], sel, 4, "best")], tabs[("E5_hybrid", last["E5_hybrid"], sel, 4, "worst")]
                B1, B2 = tabs[(other, last[other], sel, 4, "best")], tabs[(other, last[other], sel, 4, "worst")]
                d = 0.5 * (A1.win - B1.win) + 0.5 * (A2.win - B2.win)
                s[f"score_w0.5_vs_{other}_CI"] = boot(d.values, rng)
            summ[sel] = s
    json.dump(summ, open(f"{OUT}/hybrid_summary.json", "w"), indent=1, default=float)
    open(f"{OUT}/hybrid_table.md", "w").write(md)

    # plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"E0_ref": "#52514e", "E1_raw": "#9aa5b5", "E2_identity": "#2a78d6", "E3_exp5": "#86b6ef", "E4_exp10": "#184f95",
           "E5_hybrid": "#1baf7a", "E6_bon8": "#eb6834", "E7_won8": "#6250d6"}
    show = [c for c in ["E2_identity", "E6_bon8", "E7_won8", "E5_hybrid"] if c in last]
    # (1) BoN-4 vs WoN-4 win-rate plane, all checkpoints (trade-off), RM selection
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for c in show:
        d = res[(res.condition == c) & (res["select"] == "rm") & (res.N == 4)]
        b = d[d.procedure == "best"].sort_values("step"); w = d[d.procedure == "worst"].sort_values("step")
        ax.plot(100 * b.winrate.values, 100 * w.winrate.values, "-", color=col[c], alpha=.35)
        ax.scatter(100 * b.winrate.values[:-1], 100 * w.winrate.values[:-1], s=22, color=col[c], alpha=.5)
        ax.scatter(100 * b.winrate.values[-1:], 100 * w.winrate.values[-1:], s=90, color=col[c], edgecolor="white",
                   linewidth=1.5, label=NAMES[c] + " (final)", zorder=3)
    ax.axhline(50, color="#aaa", lw=1, ls=":"); ax.axvline(50, color="#aaa", lw=1, ls=":")
    ax.set_xlabel("Best-of-4 win rate vs reference (%)"); ax.set_ylabel("Worst-of-4 win rate vs reference (%)")
    ax.set_title("QASPER, RM selection: Best-of-4 vs Worst-of-4 (all checkpoints)", fontsize=10)
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="best"); fig.tight_layout()
    fig.savefig(f"{OUT}/plots/bon_vs_won_plane.png", dpi=200); plt.close(fig)
    # (2) win rate vs KL for Best-of-4 and Worst-of-4
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, proc in zip(axes, ["best", "worst"]):
        for c in show:
            d = res[(res.condition == c) & (res["select"] == "rm") & (res.N == 4) & (res.procedure == proc)].sort_values("step")
            ax.plot(d.kl, 100 * d.winrate, "o-", color=col[c], label=NAMES[c], ms=4)
        ax.axhline(50, color="#aaa", lw=1, ls=":")
        ax.set_xlabel("KL(π || π_ref) on test prompts (nats)"); ax.set_ylabel(f"{'Best' if proc == 'best' else 'Worst'}-of-4 win rate (%)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/plots/winrate_vs_kl.png", dpi=200); plt.close(fig)
    # (3) bar chart final checkpoints
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    xs = np.arange(3); wdt = 0.8 / len(show)
    for i, c in enumerate(show):
        g = {(r.N, r.procedure): r for r in final[(final.condition == c) & (final["select"] == "rm")].itertuples()}
        vals = [g[(1, "best")], g[(4, "best")], g[(4, "worst")]]
        ax.bar(xs + (i - (len(show) - 1) / 2) * wdt, [100 * v.winrate for v in vals], wdt * 0.92, color=col[c], label=NAMES[c],
               yerr=[[100 * (v.winrate - v.winrate_lo) for v in vals], [100 * (v.winrate_hi - v.winrate) for v in vals]],
               capsize=2, error_kw=dict(lw=.8))
    ax.axhline(50, color="#555", lw=1, ls=":"); ax.set_xticks(xs); ax.set_xticklabels(["Single sample", "Best-of-4", "Worst-of-4"])
    ax.set_ylabel("Win rate vs reference (%)"); ax.set_ylim(40, None); ax.legend(fontsize=7.5, ncol=2); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(f"{OUT}/plots/final_winrates.png", dpi=200); plt.close(fig)

    print(md); print(json.dumps(summ, indent=1, default=float))
    print(con[(con["select"] == "rm") & (con.metric == "win")].round(3).to_string())


if __name__ == "__main__":
    main()
