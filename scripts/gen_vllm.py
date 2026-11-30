"""Sample N responses per prompt with vLLM (optionally with a LoRA adapter).

usage: gen_vllm.py --data data/test.jsonl --n 4 --out <jsonl> [--lora <dir>] [--seed 0]
Settings come from common.GEN so calibration, PPO and evaluation sample identically.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", nargs="*", default=[], help="list of name=path adapters; one output file per adapter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODELS["policy"])
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=4096,
              gpu_memory_utilization=0.85, enable_lora=bool(args.lora), max_lora_rank=32, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    exs = read_jsonl(args.data)
    prompts = [prompt_text(tok, ex) for ex in exs]
    sp = SamplingParams(n=args.n, temperature=GEN["temperature"], top_p=GEN["top_p"], top_k=-1,
                        max_tokens=GEN["max_new_tokens"], seed=args.seed, logprobs=0)
    targets = [(None, None, args.out)] if not args.lora else []
    for spec in args.lora:
        name, path = spec.split("=", 1)
        targets.append((name, path, args.out.replace("{name}", name)))
    for i, (name, path, out) in enumerate(targets):
        t0 = time.time()
        lr = LoRARequest(name, i + 1, path) if name else None
        res = llm.generate(prompts, sp, lora_request=lr)
        rows = []
        for ex, r in zip(exs, res):
            for j, o in enumerate(r.outputs):
                rows.append(dict(qid=ex["qid"], sample=j, response=o.text.strip(), token_ids=list(o.token_ids),
                                 finish=o.finish_reason, logprob=float(o.cumulative_logprob or 0.0)))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        write_jsonl(out, rows)
        log(f"gen {name or 'base'}: {len(rows)} samples for {len(exs)} prompts from {args.data} in {time.time()-t0:.0f}s -> {out}", "gen")


if __name__ == "__main__":
    main()
