"""Build the fixed QASPER subsets (paper-disjoint) and question-only retrieved contexts.

Sampling procedure (seed 1234):
  * Official splits kept: train -> {RM-train, PPO-train} (disjoint papers), validation -> val, test -> test.
  * Questions whose every answerable annotation cites only tables/figures ("FLOAT SELECTED") are
    dropped, because table contents are not available as text.
  * A question is 'unanswerable' if a strict majority of annotators marked it so.
  * At most 2 questions per paper; unanswerable questions stratified to ~20% of each split.
  * Context: abstract + paragraphs + figure/table captions, ranked by bge-large similarity to the
    QUESTION ONLY, greedily added up to 1200 tokens, shown in document order. Gold evidence is never used.
"""
import json, random, sys, os
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

SEED = 1234
SIZES = {"rm": 400, "ppo": 480, "val": 100, "test": 120}
UNANS_FRAC = 0.20
CTX_BUDGET, PARA_MAX = 1200, 300
rng = random.Random(SEED)


def gold_answers(qas_answers):
    out = []
    for a in qas_answers["answer"]:
        if a["unanswerable"]:
            text = "Unanswerable"
        elif len(a["extractive_spans"]) > 0:
            text = ", ".join(a["extractive_spans"])
        elif a["yes_no"] is not None:
            text = "Yes" if a["yes_no"] else "No"
        else:
            text = a["free_form_answer"] or ""
        ev = [e for e in a["evidence"] if e and not e.startswith("FLOAT SELECTED")]
        out.append({"unanswerable": bool(a["unanswerable"]), "text": text, "evidence": ev,
                    "float_only": (len(a["evidence"]) > 0 and len(ev) == 0)})
    return out


def paper_paragraphs(row):
    paras = [("Abstract", row.abstract.strip())] if row.abstract else []
    for sec, ps in zip(row.full_text["section_name"], row.full_text["paragraphs"]):
        for p in ps:
            p = p.strip()
            if len(p) > 20:
                paras.append((sec or "", p))
    ft = row.figures_and_tables
    if ft is not None and "caption" in ft:
        for c in ft["caption"]:
            if c and len(c) > 10:
                paras.append(("Caption", f"Caption: {c.strip()}"))
    return paras


def collect(df, split):
    items = []
    for row in df.itertuples():
        q = row.qas
        for i in range(len(q["question"])):
            ga = gold_answers(q["answers"][i])
            if not ga:
                continue
            n_un = sum(g["unanswerable"] for g in ga)
            unans = n_un * 2 > len(ga)
            answ = [g for g in ga if not g["unanswerable"]]
            if not unans and answ and all(g["float_only"] for g in answ):
                continue
            items.append(dict(qid=q["question_id"][i], paper_id=row.id, split=split, title=row.title,
                              question=q["question"][i], unanswerable=unans,
                              gold_answers=[{"text": g["text"], "unanswerable": g["unanswerable"]} for g in ga],
                              gold_evidence=sorted({e for g in answ for e in g["evidence"]}),
                              _ev_sets=[g["evidence"] for g in answ if g["evidence"]]))
    return items


def sample(items, n):
    by_paper = {}
    for it in items:
        by_paper.setdefault(it["paper_id"], []).append(it)
    pool = []
    for pid in sorted(by_paper):
        qs = by_paper[pid][:]
        rng.shuffle(qs)
        pool += qs[:2]
    un = [x for x in pool if x["unanswerable"]]
    an = [x for x in pool if not x["unanswerable"]]
    rng.shuffle(un); rng.shuffle(an)
    n_un = min(len(un), round(UNANS_FRAC * n))
    chosen = un[:n_un] + an[: n - n_un]
    rng.shuffle(chosen)
    return chosen, len(pool), len(un)


def main():
    from transformers import AutoTokenizer, AutoModel
    dfs = {s: pd.read_parquet(f"{SCR}/qasper/{s}.parquet") for s in ["train", "validation", "test"]}
    stats = {s: dict(papers=len(d), questions=int(sum(len(r.qas["question"]) for r in d.itertuples()))) for s, d in dfs.items()}
    train_ids = sorted(dfs["train"].id.tolist())
    rng.shuffle(train_ids)
    rm_papers = set(train_ids[: int(0.45 * len(train_ids))])
    parts = {
        "rm": collect(dfs["train"][dfs["train"].id.isin(rm_papers)], "train"),
        "ppo": collect(dfs["train"][~dfs["train"].id.isin(rm_papers)], "train"),
        "val": collect(dfs["validation"], "validation"),
        "test": collect(dfs["test"], "test"),
    }
    chosen = {}
    for k, items in parts.items():
        chosen[k], npool, nun = sample(items, SIZES[k])
        stats[f"pool_{k}"] = dict(eligible_questions=len(items), after_2_per_paper=npool, unanswerable_in_pool=nun)

    rows = {r.id: r for d in dfs.values() for r in d.itertuples()}
    tok = AutoTokenizer.from_pretrained(MODELS["policy"])
    rpath = snapshot(MODELS["retriever"])
    rtok = AutoTokenizer.from_pretrained(rpath)
    renc = AutoModel.from_pretrained(rpath, torch_dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def embed(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            b = rtok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            h = renc(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
        return torch.cat(out)

    papers_out, para_cache = {}, {}
    for k in chosen:
        for ex in chosen[k]:
            pid = ex["paper_id"]
            if pid not in para_cache:
                paras = paper_paragraphs(rows[pid])
                para_cache[pid] = (paras, embed([p for _, p in paras]))
                papers_out[pid] = {"paper_id": pid, "title": rows[pid].title, "text": "\n".join(p for _, p in paras)}
            paras, E = para_cache[pid]
            qv = embed(["Represent this sentence for searching relevant passages: " + ex["question"]])[0]
            order = torch.argsort(E @ qv, descending=True).tolist()
            picked, used = [], 0
            for j in order:
                ids = tok(paras[j][1], add_special_tokens=False)["input_ids"]
                if len(ids) > PARA_MAX:
                    ids = ids[:PARA_MAX]
                if used + len(ids) > CTX_BUDGET:
                    if used > CTX_BUDGET * 0.8:
                        break
                    continue
                picked.append((j, tok.decode(ids)))
                used += len(ids)
            picked.sort()
            ex["context_paragraphs"] = [t for _, t in picked]
            ex["context_tokens"] = used
            picked_full = [paras[j][1] for j, _ in picked]
            # Evidence recall (reporting only; never shown to the policy).
            def hit(e):
                return any(e[:200] in p or p[:200] in e for p in picked_full)
            ev_sets = ex.pop("_ev_sets")
            ex["evidence_any_hit"] = bool(any(hit(e) for s in ev_sets for e in s)) if ev_sets else None
            ex["evidence_recall"] = max(sum(hit(e) for e in s) / len(s) for s in ev_sets) if ev_sets else None

    os.makedirs(f"{PROJ}/data", exist_ok=True)
    for k in chosen:
        write_jsonl(f"{PROJ}/data/{k}.jsonl", chosen[k])
    write_jsonl(f"{SCR}/papers.jsonl", list(papers_out.values()))

    summary = {"seed": SEED, "sizes": SIZES, "unanswerable_target_frac": UNANS_FRAC, "official_split_stats": stats,
               "rm_train_paper_count": len(rm_papers), "subset_ids": {}}
    for k, xs in chosen.items():
        ans = [x for x in xs if not x["unanswerable"]]
        summary[k] = dict(n=len(xs), papers=len({x['paper_id'] for x in xs}),
                          unanswerable=sum(x["unanswerable"] for x in xs),
                          mean_ctx_tokens=float(np.mean([x["context_tokens"] for x in xs])),
                          evidence_any_hit=float(np.mean([x["evidence_any_hit"] for x in ans if x["evidence_any_hit"] is not None])),
                          evidence_recall=float(np.mean([x["evidence_recall"] for x in ans if x["evidence_recall"] is not None])))
        summary["subset_ids"][k] = [{"qid": x["qid"], "paper_id": x["paper_id"]} for x in xs]
    sets = {k: {x["paper_id"] for x in xs} for k, xs in chosen.items()}
    summary["paper_overlap"] = {f"{a}-{b}": len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
    json.dump(summary, open(f"{PROJ}/data/subset_ids.json", "w"), indent=1)
    log("data prep: " + json.dumps({k: summary[k] for k in chosen}) + " overlap=" + json.dumps(summary["paper_overlap"]), "data")


if __name__ == "__main__":
    main()
