"""Train the evidence-groundedness reward model with the Bradley-Terry loss
   L = -log sigmoid(r(x, y_w) - r(x, y_l))
on silver preference pairs (data/rm_pairs_rm.jsonl); validate on held-out val pairs (dev split papers)."""
import json, math, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from rm import RM_DIR, MAX_LEN, rm_text

CFG = dict(base=MODELS["rm_base"], lr=1e-5, epochs=2, pairs_per_step=16, micro_pairs=4, warmup=20,
           weight_decay=0.0, max_len=MAX_LEN, seed=0, grad_clip=1.0)


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
    random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    tok = AutoTokenizer.from_pretrained(CFG["base"]); tok.padding_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(CFG["base"], num_labels=1, dtype=torch.bfloat16).cuda()
    model.config.pad_token_id = tok.pad_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    exs = {e["qid"]: e for s in ["rm", "val"] for e in read_jsonl(f"{PROJ}/data/{s}.jsonl")}
    tr = read_jsonl(f"{PROJ}/data/rm_pairs_rm.jsonl"); va = read_jsonl(f"{PROJ}/data/rm_pairs_val.jsonl")

    def batch_scores(pairs, grad):
        texts = []
        for p in pairs:
            e = exs[p["qid"]]
            texts += [rm_text(tok, e, p["chosen"]), rm_text(tok, e, p["rejected"])]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=CFG["max_len"]).to("cuda")
        with torch.set_grad_enabled(grad):
            s = model(**enc).logits[:, 0].float()
        return s[0::2], s[1::2]

    def evaluate():
        model.eval(); acc, n, by = 0, 0, {}
        for i in range(0, len(va), 16):
            b = va[i:i + 16]
            w, l = batch_scores(b, False)
            for p, d in zip(b, (w - l).tolist()):
                ok = float(d > 0); acc += ok; n += 1
                by.setdefault(p["type"], []).append(ok)
        model.train()
        return acc / n, {k: (float(np.mean(v)), len(v)) for k, v in by.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    steps = CFG["epochs"] * math.ceil(len(tr) / CFG["pairs_per_step"])
    sch = get_cosine_schedule_with_warmup(opt, CFG["warmup"], steps)
    acc0, _ = evaluate()
    log(f"RM training: {len(tr)} train pairs, {len(va)} val pairs, {steps} steps; val acc before training={acc0:.3f}", "rm")
    hist, step, best, t0 = [], 0, -1, time.time()
    model.train()
    for ep in range(CFG["epochs"]):
        random.shuffle(tr)
        for i in range(0, len(tr), CFG["pairs_per_step"]):
            b = tr[i:i + CFG["pairs_per_step"]]; tot = 0.0
            for j in range(0, len(b), CFG["micro_pairs"]):
                mb = b[j:j + CFG["micro_pairs"]]
                w, l = batch_scores(mb, True)
                loss = -torch.nn.functional.logsigmoid(w - l).mean() * len(mb) / len(b)
                loss.backward(); tot += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]).item()
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 25 == 0:
                hist.append(dict(step=step, loss=tot, grad_norm=gn, lr=sch.get_last_lr()[0]))
                print(json.dumps(hist[-1]), flush=True)
        acc, by = evaluate()
        hist.append(dict(epoch=ep + 1, val_acc=acc, by_type=by))
        log(f"RM epoch {ep+1}: val pairwise acc={acc:.3f} by type={by} ({time.time()-t0:.0f}s)", "rm")
        if acc > best:
            best = acc
            model.save_pretrained(RM_DIR); tok.save_pretrained(RM_DIR)
    os.makedirs(f"{PROJ}/results/rm", exist_ok=True)
    json.dump(dict(config=CFG, history=hist, best_val_acc=best, val_acc_untrained=acc0),
              open(f"{PROJ}/results/rm/train_history.json", "w"), indent=1)
    json.dump(CFG, open(f"{PROJ}/configs/rm_train.json", "w"), indent=1)


if __name__ == "__main__":
    main()
