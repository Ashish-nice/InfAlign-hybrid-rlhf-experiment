"""Reward model: Qwen2.5-0.5B-Instruct + scalar head, scored at the last token of
(system, user=question+retrieved context, assistant=answer). Trained with Bradley-Terry."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RM_DIR = os.environ.get("RM_DIR", f"{SCR}/models/rm_groundedness")
MAX_LEN = 2048


def rm_text(tok, ex, answer):
    msgs = chat_messages(ex) + [{"role": "assistant", "content": answer}]
    return tok.apply_chat_template(msgs, tokenize=False)


class RewardScorer:
    def __init__(self, path=RM_DIR, device="cuda"):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.m = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def score(self, exs, answers, bs=32):
        texts = [rm_text(self.tok, e, a) for e, a in zip(exs, answers)]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=MAX_LEN).to(self.device)
            s = self.m(**enc).logits[:, 0].float().cpu().tolist()
            for j, v in zip(idx, s):
                out[j] = v
        return out
