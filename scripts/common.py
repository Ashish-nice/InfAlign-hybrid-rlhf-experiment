"""Shared paths, prompt format, and text utilities for the InfAlign-on-QASPER experiment."""
import json, os, re, string, collections, time, datetime

PROJ = "/nfs_home/users/goel/experiments/InfAlign_with_BoN"
SCR = "/scratch/users/goel/infalign"
MODELS = {
    "policy": f"{SCR}/models/Qwen2.5-1.5B-Instruct",
    "rm_base": f"{SCR}/models/Qwen2.5-0.5B-Instruct",
    "judge": "/nfs_home/users/goel/scratch/gorang_hf_vllm/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots",
    "nli": "/nfs_home/users/goel/scratch/gorang_hf_vllm/models/hub/models--MoritzLaurer--DeBERTa-v3-base-mnli-fever-anli/snapshots",
    "retriever": "/nfs_home/users/goel/scratch/gorang_hf_vllm/models/hub/models--BAAI--bge-large-en-v1.5/snapshots",
}


def snapshot(path):
    """Resolve an HF cache 'snapshots' dir to its single snapshot folder."""
    if path.endswith("snapshots"):
        subs = sorted(os.listdir(path))
        return os.path.join(path, subs[-1])
    return path


SYSTEM_PROMPT = (
    "You are a careful scientific assistant. Answer the question using only the provided excerpts "
    "from the paper. Be concise (one to three sentences). Do not state facts that are not supported "
    "by the excerpts. If the excerpts do not contain the answer, reply exactly: Unanswerable."
)

# Sampling settings shared by calibration, PPO rollouts and Best-of-N evaluation.
GEN = dict(temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=128)


def user_message(ex):
    ctx = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(ex["context_paragraphs"]))
    return f"Paper title: {ex['title']}\n\nExcerpts:\n{ctx}\n\nQuestion: {ex['question']}"


def chat_messages(ex):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(ex)}]


def prompt_text(tok, ex):
    return tok.apply_chat_template(chat_messages(ex), tokenize=False, add_generation_prompt=True)


ABSTAIN_RE = re.compile(
    r"\b(unanswerable|cannot be answered|can ?not be determined|not (?:possible|able) to (?:answer|determine)|"
    r"(?:excerpts|paper|text|context) (?:does|do) not (?:provide|mention|specify|contain|state|include|say)|"
    r"no (?:information|mention) (?:is|was)? ?(?:provided|given|available)|not (?:mentioned|specified|stated|provided) in)\b",
    re.I,
)


def is_abstain(ans):
    a = ans.strip()
    return bool(ABSTAIN_RE.search(a[:200]))


NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?%?")


def numbers(text):
    return set(m.group(0).rstrip("%").replace(",", "") for m in NUM_RE.finditer(text))


# ---- Official-style QASPER answer F1 (normalisation follows the SQuAD/QASPER evaluator) ----
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p and not g:
        return 1.0
    common = collections.Counter(p) & collections.Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def answer_f1(pred, gold_answers):
    """Max token F1 over annotators. Abstentions map to the string 'Unanswerable'."""
    pred_s = "Unanswerable" if is_abstain(pred) else pred
    return max(token_f1(pred_s, g["text"]) for g in gold_answers)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 2]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def log(msg, tag="info"):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} [{tag}] {msg}"
    print(line, flush=True)
    with open(f"{PROJ}/logs/experiment_log.md", "a") as f:
        f.write(line + "\n")


def elapsed_hours():
    start = datetime.datetime.fromisoformat(open(f"{PROJ}/logs/START_TIME").read().strip())
    return (datetime.datetime.now(start.tzinfo) - start).total_seconds() / 3600
