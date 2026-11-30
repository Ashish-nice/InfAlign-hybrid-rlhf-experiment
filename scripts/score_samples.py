"""Add RM scores and policy/reference log-probs to generated evaluation samples.

usage: score_samples.py --data data/test.jsonl --samples <in.jsonl> [--adapter <lora dir>] --out <out.jsonl>
KL(pi || pi_ref) is estimated per prompt by the Monte-Carlo mean of log pi(y|x) - log pi_ref(y|x) over the
samples y ~ pi (token ids exactly as sampled by vLLM, scored here with HF in bf16 for both models).
"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from rm import RewardScorer


@torch.no_grad()
def logprobs(model, tok, prompts, toks, bs=16):
    out = [0.0] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        p_ids = [tok(prompts[i], add_special_tokens=False)["input_ids"] for i in idx]
        seqs = [p + toks[i] for p, i in zip(p_ids, idx)]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id); mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, L - len(s):] = torch.tensor(s); mask[k, L - len(s):] = 1
        ids, mask = ids.cuda(), mask.cuda()
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        for k, i in enumerate(idx):
            T = len(toks[i])
            out[i] = float(lp[k, L - 1 - T:].sum()) if T else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--adapter", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    exs = {e["qid"]: e for e in read_jsonl(a.data)}
    S = read_jsonl(a.samples)
    rm = RewardScorer()
    sc = rm.score([exs[s["qid"]] for s in S], [s["response"] for s in S])
    del rm; torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(MODELS["policy"])
    base = AutoModelForCausalLM.from_pretrained(MODELS["policy"], dtype=torch.bfloat16).cuda().eval()
    prompts = [prompt_text(tok, exs[s["qid"]]) for s in S]
    toks = [s["token_ids"] for s in S]
    lref = logprobs(base, tok, prompts, toks)
    if a.adapter:
        from peft import PeftModel
        pol = PeftModel.from_pretrained(base, a.adapter).eval()
        lpol = logprobs(pol, tok, prompts, toks)
    else:
        lpol = lref
    for s, r, x, y in zip(S, sc, lpol, lref):
        s.update(rm_score=r, logp_policy=x, logp_ref=y)
    write_jsonl(a.out, S)
    kl = sum(x - y for x, y in zip(lpol, lref)) / len(S)
    log(f"scored {len(S)} samples from {a.samples} (adapter={a.adapter}): mean RM={sum(sc)/len(sc):.3f}, MC KL={kl:.3f}", "eval")


if __name__ == "__main__":
    main()
