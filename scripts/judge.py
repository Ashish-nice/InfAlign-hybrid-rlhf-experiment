"""Independent evaluator: Qwen2.5-7B-Instruct (vLLM, greedy, JSON-schema constrained) as claim-level verifier.

The judge is a different model (7B vs the 0.5B RM), sees different information (retrieved context PLUS the
gold evidence paragraphs and the gold annotator answers), and never selects candidates; it only scores them.
For each (question, answer): split into atomic factual claims; label each SUPPORTED / UNSUPPORTED /
CONTRADICTED against the source text; give an answer-correctness verdict vs the reference answers.
Short pure abstentions (regex, <= 12 words) are not sent to the judge: they contain no claims, and their
correctness is determined by the gold answerability label.
Results are cached by (qid, response) so identical responses across conditions are judged once.

usage: judge.py --data data/test.jsonl --samples a.jsonl b.jsonl ...
"""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *

CACHE = f"{PROJ}/evaluation/judge_cache.jsonl"
SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "maxItems": 12, "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"},
                           "label": {"type": "string", "enum": ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]}},
            "required": ["claim", "label"]}},
        "abstains": {"type": "boolean"},
        "correctness": {"type": "string", "enum": ["correct", "partially_correct", "incorrect"]},
    },
    "required": ["claims", "abstains", "correctness"],
}
JUDGE_SYS = (
    "You are a meticulous fact-checker for answers about scientific papers. You judge strictly against the "
    "provided source text, never against your own background knowledge."
)
JUDGE_TMPL = """SOURCE TEXT (passages from the paper "{title}"):
{source}

QUESTION: {question}

REFERENCE ANSWERS written by expert annotators:
{refs}

CANDIDATE ANSWER:
{answer}

Instructions:
1. Break the CANDIDATE ANSWER into atomic factual claims about the paper (who/what/how/numbers/results). Do not
   create claims for statements that merely say information is missing. If the candidate only abstains, return no claims.
2. Label each claim against the SOURCE TEXT: SUPPORTED (stated or directly implied by the source), CONTRADICTED
   (the source says otherwise), or UNSUPPORTED (not stated in the source, including fabricated numbers, names or results).
3. "abstains": true if the candidate declines to answer or says the paper/excerpts do not contain the answer.
4. "correctness" compared with the REFERENCE ANSWERS: "correct" if it gives the reference answer's key content
   (or correctly abstains when the references say the question is unanswerable), "partially_correct" if it gives
   part of it, otherwise "incorrect". Abstaining on an answerable question is "incorrect".
Respond with JSON only."""


def key(qid, resp):
    return hashlib.sha1((qid + "\x00" + resp).encode()).hexdigest()


def source_text(ex):
    paras = list(dict.fromkeys(ex["context_paragraphs"] + ex["gold_evidence"]))
    return "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(paras))


def refs(ex):
    if ex["unanswerable"]:
        return "- The annotators marked this question as UNANSWERABLE from the paper."
    return "\n".join(f"- {g['text']}" for g in ex["gold_answers"] if not g["unanswerable"])


def summarize(j, ex, resp):
    labs = [c["label"] for c in j.get("claims", [])]
    n = len(labs)
    ab = bool(j.get("abstains")) or (n == 0 and is_abstain(resp))
    corr = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}[j.get("correctness", "incorrect")]
    if ab and n == 0:
        corr = 1.0 if ex["unanswerable"] else 0.0
    return dict(n_claims=n, n_supported=labs.count("SUPPORTED"), n_unsupported=labs.count("UNSUPPORTED"),
                n_contradicted=labs.count("CONTRADICTED"), abstain=ab, judge_correct=corr,
                supported_frac=(labs.count("SUPPORTED") / n) if n else None,
                has_unsupported=(n - labs.count("SUPPORTED")) > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{PROJ}/data/test.jsonl")
    ap.add_argument("--samples", nargs="+", required=True)
    a = ap.parse_args()
    exs = {e["qid"]: e for e in read_jsonl(a.data)}
    cache = {}
    if os.path.exists(CACHE):
        for r in read_jsonl(CACHE):
            cache[r["key"]] = r
    todo = {}
    for path in a.samples:
        for s in read_jsonl(path):
            k = key(s["qid"], s["response"])
            if k in cache or k in todo:
                continue
            if is_abstain(s["response"]) and len(s["response"].split()) <= 12:
                ex = exs[s["qid"]]
                cache[k] = dict(key=k, qid=s["qid"], response=s["response"], raw=None, rule="short_abstention",
                                **summarize({"claims": [], "abstains": True, "correctness": "incorrect"}, ex, s["response"]))
            else:
                todo[k] = s
    log(f"judge: {len(todo)} new (qid,response) pairs to judge; {len(cache)} cached", "judge")
    if todo:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
        llm = LLM(model=snapshot(MODELS["judge"]), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88,
                  enable_prefix_caching=True, seed=0)
        tok = llm.get_tokenizer()
        items = list(todo.items())
        prompts = []
        for k, s in items:
            ex = exs[s["qid"]]
            msg = JUDGE_TMPL.format(title=ex["title"], source=source_text(ex), question=ex["question"],
                                    refs=refs(ex), answer=s["response"] or "(empty)")
            prompts.append(tok.apply_chat_template([{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": msg}],
                                                   tokenize=False, add_generation_prompt=True))
        sp = SamplingParams(temperature=0.0, max_tokens=900, guided_decoding=GuidedDecodingParams(json=SCHEMA))
        t0 = time.time()
        res = llm.generate(prompts, sp)
        nfail = 0
        for (k, s), r in zip(items, res):
            txt = r.outputs[0].text
            try:
                j = json.loads(txt)
            except Exception:
                nfail += 1
                j = {"claims": [], "abstains": False, "correctness": "incorrect", "_parse_error": True}
            cache[k] = dict(key=k, qid=s["qid"], response=s["response"], raw=j, rule="judge",
                            parse_error=bool(j.get("_parse_error")), **summarize(j, exs[s["qid"]], s["response"]))
        log(f"judge: {len(items)} judged in {time.time()-t0:.0f}s, {nfail} JSON parse failures", "judge")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    write_jsonl(CACHE, list(cache.values()))


if __name__ == "__main__":
    main()
