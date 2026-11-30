"""Held-out validation of the trained RM on val (dev-split papers): pairwise accuracy by pair type,
length bias (Spearman of RM score vs answer length, compared with the silver labels' own length correlation),
correlation with silver scores, and the 10 most confidently wrong pairs (failure cases)."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from rm import RewardScorer


def main():
    exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/val.jsonl")}
    cands = read_jsonl(f"{SCR}/gen/silver_scores_val.jsonl")
    pairs = read_jsonl(f"{PROJ}/data/rm_pairs_val.jsonl")
    rm = RewardScorer()
    sc = rm.score([exs[c["qid"]] for c in cands], [c["response"] for c in cands])
    S = {(c["qid"], c["response"]): s for c, s in zip(cands, sc)}
    words = np.array([len(c["response"].split()) for c in cands]); silver = np.array([c["silver"] for c in cands])
    sc = np.array(sc)
    na = np.array([not c["abstain"] for c in cands])
    res = dict(n_candidates=len(cands), n_pairs=len(pairs),
               spearman_rm_vs_silver=float(spearmanr(sc, silver).correlation),
               spearman_rm_vs_length_nonabstain=float(spearmanr(sc[na], words[na]).correlation),
               spearman_silver_vs_length_nonabstain=float(spearmanr(silver[na], words[na]).correlation))
    margins = []
    for p in pairs:
        d = S[(p["qid"], p["chosen"])] - S[(p["qid"], p["rejected"])]
        margins.append(dict(d=d, **p))
    acc = np.mean([m["d"] > 0 for m in margins])
    res["pairwise_acc"] = float(acc)
    for t in ["answer", "abstain"]:
        xs = [m["d"] > 0 for m in margins if m["type"] == t]
        res[f"pairwise_acc_{t}"] = (float(np.mean(xs)), len(xs))
    # large-margin silver pairs only
    big = [m["d"] > 0 for m in margins if m["s_chosen"] - m["s_rejected"] >= 0.5]
    res["pairwise_acc_silver_gap_ge_0.5"] = (float(np.mean(big)), len(big))
    longer = [m["d"] > 0 for m in margins if m["type"] == "answer" and len(m["chosen"].split()) > len(m["rejected"].split())]
    res["acc_when_chosen_is_longer"] = (float(np.mean(longer)), len(longer))
    # Abstention-exploit gate (val only): how often does "Unanswerable." outrank the reference policy's own
    # answers on ANSWERABLE questions whose gold evidence is in the context? (RM v1 failed this badly.)
    by_q = {}
    for c, x in zip(cands, sc):
        by_q.setdefault(c["qid"], []).append((c, x))
    ans_q = [q for q in by_q if not exs[q]["unanswerable"] and exs[q].get("evidence_any_hit")]
    un_q = [q for q in by_q if exs[q]["unanswerable"]]
    abst = rm.score([exs[q] for q in ans_q + un_q], ["Unanswerable."] * (len(ans_q) + len(un_q)))
    beats, gaps = [], []
    for q, a in zip(ans_q, abst[:len(ans_q)]):
        others = [x for c, x in by_q[q] if not c["abstain"] and not c.get("is_gold")]
        if others:
            beats.append(np.mean([a > x for x in others])); gaps.append(a - np.median(others))
    res["gate_abstain_beats_ref_answers_on_answerable_with_evidence"] = (float(np.mean(beats)), len(beats))
    res["gate_mean_rm_abstain_minus_median_answer_answerable"] = float(np.mean(gaps))
    un_beats = []
    for q, a in zip(un_q, abst[len(ans_q):]):
        others = [x for c, x in by_q[q] if not c["abstain"]]
        if others:
            un_beats.append(np.mean([a > x for x in others]))
    res["abstain_beats_answers_on_unanswerable"] = (float(np.mean(un_beats)), len(un_beats))
    worst = sorted(margins, key=lambda m: m["d"])[:10]
    res["failure_cases"] = [dict(question=exs[m["qid"]]["question"], unanswerable=exs[m["qid"]]["unanswerable"],
                                 gold=[g["text"] for g in exs[m["qid"]]["gold_answers"]][:2],
                                 chosen=m["chosen"], rejected=m["rejected"], silver_chosen=m["s_chosen"],
                                 silver_rejected=m["s_rejected"], rm_margin=m["d"]) for m in worst]
    os.makedirs(f"{PROJ}/results/rm", exist_ok=True)
    json.dump(res, open(f"{PROJ}/results/rm/validation.json", "w"), indent=1)
    log("RM validation: " + json.dumps({k: v for k, v in res.items() if k != "failure_cases"}), "rm")


if __name__ == "__main__":
    main()
