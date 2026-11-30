"""Silver evidence-groundedness labels -> Bradley-Terry preference pairs.

For each RM-train / val question: candidates = 8 reference-policy samples + 1 gold annotator answer.
Each candidate gets a silver score s(y) using DeBERTa-v3-mnli-fever-anli (NLI) with premises =
gold evidence paragraphs U retrieved context paragraphs (all text from the paper itself):

  answerable, non-abstaining:
      s = 0.55*support + 0.25*F1(y, gold) - 0.30*contradiction - 0.15*min(#numbers not in paper, 2)
          - 0.03*max(0, #sentences - 3)
      support       = mean over answer sentences of max_premise P(entail)
      contradiction = max over sentences of P(contradict | best gold-evidence premise), if not entailed
  answerable, abstaining:     0.0 if gold evidence was retrieved into the context, else 0.35   (v1: 0.15 / 0.45)
  (v2) every question also gets the canonical candidate "Unanswerable." 
  unanswerable, abstaining:   0.90
  unanswerable, answering:    0.10 + 0.20*support
Pairs: all candidate pairs with |s_w - s_l| >= 0.25, at most 12 per question (random).
Gold evidence is used ONLY here, to build training labels on the train split (and val labels for RM validation).
"""
import argparse, os, sys, random, itertools, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

MARGIN, MAX_PAIRS = 0.25, 12
ABSTAIN_CANON = "Unanswerable."


def load_papers():
    return {p["paper_id"]: p["text"] for p in read_jsonl(f"{SCR}/papers.jsonl")}


class NLI:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        p = snapshot(MODELS["nli"])
        self.tok = AutoTokenizer.from_pretrained(p)
        self.m = AutoModelForSequenceClassification.from_pretrained(p, dtype=torch.float16).cuda().eval()
        lab = {v.lower(): int(k) for k, v in self.m.config.id2label.items()}
        self.ie, self.ic = lab["entailment"], lab["contradiction"]

    @torch.no_grad()
    def probs(self, pairs, bs=128):
        out = []
        for i in range(0, len(pairs), bs):
            b = pairs[i:i + bs]
            enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to("cuda")
            pr = torch.softmax(self.m(**enc).logits.float(), -1)
            out.append(pr[:, [self.ie, self.ic]].cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 2))


def hypotheses(q, ans):
    sents = split_sentences(ans) or [ans]
    return [s if len(s.split()) >= 6 else f'The answer to the question "{q}" is: {s}' for s in sents]


def score_candidates(nli, ex, cands, paper_text):
    gold_ev = ex["gold_evidence"]
    premises = list(dict.fromkeys(gold_ev + ex["context_paragraphs"]))
    jobs, meta = [], []
    for ci, a in enumerate(cands):
        if is_abstain(a):
            continue
        for si, h in enumerate(hypotheses(ex["question"], a)):
            for pi, p in enumerate(premises):
                jobs.append((p, h)); meta.append((ci, si, pi < len(gold_ev)))
    pr = nli.probs(jobs)
    ent, con = {}, {}
    for (ci, si, is_gold), (e, c) in zip(meta, pr):
        ent[(ci, si)] = max(ent.get((ci, si), 0.0), float(e))
        if is_gold:
            con[(ci, si)] = max(con.get((ci, si), 0.0), float(c))
    paper_nums = numbers(paper_text + " " + ex["title"])
    out = []
    for ci, a in enumerate(cands):
        d = {"abstain": is_abstain(a)}
        if d["abstain"]:
            if ex["unanswerable"]:
                s = 0.90
            else:
                s = 0.0 if ex.get("evidence_any_hit") else 0.35
        else:
            ns = len(hypotheses(ex["question"], a))
            sup = float(np.mean([ent.get((ci, si), 0.0) for si in range(ns)]))
            ctr = max([con.get((ci, si), 0.0) for si in range(ns) if ent.get((ci, si), 0.0) < 0.5] or [0.0])
            bad_nums = len(numbers(a) - paper_nums - numbers(ex["question"]))
            f1 = answer_f1(a, ex["gold_answers"])
            if ex["unanswerable"]:
                s = 0.10 + 0.20 * sup
            else:
                s = 0.55 * sup + 0.25 * f1 - 0.30 * ctr - 0.15 * min(bad_nums, 2) - 0.03 * max(0, ns - 3)
            d.update(support=sup, contradiction=ctr, bad_numbers=bad_nums, f1=f1, n_sent=ns)
        d["silver"] = float(s)
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["rm", "val"])
    args = ap.parse_args()
    rng = random.Random(0)
    nli = NLI()
    papers = load_papers()
    for split in args.splits:
        exs = {e["qid"]: e for e in read_jsonl(f"{PROJ}/data/{split}.jsonl")}
        samples = read_jsonl(f"{SCR}/gen/rmdata_{split}.jsonl")
        by_q = {}
        for s in samples:
            by_q.setdefault(s["qid"], []).append(s["response"])
        pairs, scored = [], []
        for qid, resp in by_q.items():
            ex = exs[qid]
            gold = next((g["text"] for g in ex["gold_answers"] if g["unanswerable"] == ex["unanswerable"]), None)
            gold = "Unanswerable." if ex["unanswerable"] else gold
            # v2: every question also gets the canonical abstention as a candidate, so the RM sees abstentions on
            # answerable questions (the reference policy itself rarely abstains -> v1 RM rewarded abstaining everywhere).
            cands = list(dict.fromkeys([r for r in resp if r] + ([gold] if gold else []) + [ABSTAIN_CANON]))
            sc = score_candidates(nli, ex, cands, papers[ex["paper_id"]])
            for a, d in zip(cands, sc):
                scored.append(dict(qid=qid, response=a, is_gold=(a == gold), **d))
            cand_pairs = [(i, j) for i, j in itertools.combinations(range(len(cands)), 2)
                          if abs(sc[i]["silver"] - sc[j]["silver"]) >= MARGIN]
            rng.shuffle(cand_pairs)
            for i, j in cand_pairs[:MAX_PAIRS]:
                w, l = (i, j) if sc[i]["silver"] > sc[j]["silver"] else (j, i)
                pairs.append(dict(qid=qid, chosen=cands[w], rejected=cands[l],
                                  s_chosen=sc[w]["silver"], s_rejected=sc[l]["silver"],
                                  type=("abstain" if sc[w]["abstain"] or sc[l]["abstain"] else "answer")))
        write_jsonl(f"{PROJ}/data/rm_pairs_{split}.jsonl", pairs)
        write_jsonl(f"{SCR}/gen/silver_scores_{split}.jsonl", scored)
        lens_w = np.mean([len(p["chosen"].split()) for p in pairs]); lens_l = np.mean([len(p["rejected"].split()) for p in pairs])
        log(f"silver labels {split}: {len(by_q)} questions, {len(scored)} candidates, {len(pairs)} pairs "
            f"(abstain-involving {sum(p['type']=='abstain' for p in pairs)}); mean words chosen={lens_w:.1f} rejected={lens_l:.1f}", "rm")


if __name__ == "__main__":
    main()
