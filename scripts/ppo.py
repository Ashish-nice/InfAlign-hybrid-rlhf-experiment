"""KL-regularised PPO for InfAlign-CTRL (and the raw-reward baseline), single GPU, plain PyTorch.

Objective per prompt x:   max_pi  E_{y~pi}[ R(x,y) ]  -  beta * KL(pi(.|x) || pi_ref(.|x))
  cond=raw      R = a_raw * (r(x,y) - mu_ref) / sd_ref + 0.5            (conventional RLHF; global z-score)
  cond=identity R = C(x,y)                                              (InfAlign-CTRL, Phi(u)=u)
  cond=expT     R = a_T * (exp(T*C) - m_T) / s_T + 0.5                  (InfAlign-CTRL, Phi(u)=exp(T u))
  cond=bon      Phi_BoN(u) = (e^{tu}-1)/(e^t-1)                         (end-sem: Best-of-N curve, t=--t)
  cond=won      Phi_WoN(u) = (1-e^{-tu})/(1-e^{-t})                     (end-sem: Worst-of-N curve)
  cond=hybrid   Phi_hyb(u) = alpha*Phi_BoN(u) + (1-alpha)*Phi_WoN(u)    (end-sem: InfAlign hybrid, alpha=--alpha)
                the bon/won/hybrid curves are std-matched exactly like expT: R = a*(Phi(C)-m)/s + 0.5
where C(x,y) = (1/K) sum_k [1{r(x,y)>r(x,z_k)} + 0.5*1{r(x,y)=r(x,z_k)}] over K cached reference samples
z_k ~ pi_ref(.|x) (searchsorted on the sorted cached scores). The affine rescalings (a, m, s) make every
reward have std 1/sqrt(12) under pi_ref, i.e. the same scale as the identity-calibrated reward; an affine map
of R only rescales the effective beta (beta_eff for the un-normalised Phi = beta * s_T / a_T; logged).

KL is applied per token (k1 estimator log pi - log pi_ref) inside the reward, the sequence reward is added at
the final response token, advantages by GAE (gamma=1, lambda=0.95), clipped PPO policy and value losses.
Policy = Qwen2.5-1.5B-Instruct + LoRA; pi_ref = same base with adapters disabled (frozen).
Critic = Qwen2.5-0.5B initialised from the trained reward model (token-level value head). RM frozen.
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from rm import RewardScorer, RM_DIR

ISQ12 = 1.0 / math.sqrt(12.0)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["raw", "identity", "exp5", "exp10", "bon", "won", "hybrid"])
    ap.add_argument("--t", type=float, default=8.0, help="tilt for bon/won/hybrid curves")
    ap.add_argument("--alpha", type=float, default=0.5, help="hybrid weight on the Best-of-N curve")
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--save_every", type=int, default=15)
    ap.add_argument("--prompts_per_step", type=int, default=32)
    ap.add_argument("--samples_per_prompt", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--critic_lr", type=float, default=1e-5)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vclip", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=100)
    ap.add_argument("--kl_stop", type=float, default=25.0, help="abort if mean sequence KL exceeds this (nats)")
    return ap.parse_args()


def phi_bon(u, t):
    return np.expm1(t * u) / math.expm1(t)


def phi_won(u, t):
    return -np.expm1(-t * u) / (-math.expm1(-t))


def make_phi(cond, t=8.0, alpha=0.5):
    """Transform Phi on the calibrated reward u in [0,1]; None for raw/identity."""
    if cond in ("exp5", "exp10"):
        T = {"exp5": 5.0, "exp10": 10.0}[cond]
        return lambda u: np.exp(T * u)
    if cond == "bon":
        return lambda u: phi_bon(u, t)
    if cond == "won":
        return lambda u: phi_won(u, t)
    if cond == "hybrid":
        return lambda u: alpha * phi_bon(u, t) + (1.0 - alpha) * phi_won(u, t)
    return None


class RewardFn:
    def __init__(self, cond, t=8.0, alpha=0.5):
        cal = json.load(open(f"{PROJ}/calibration/ref_scores.json"))
        self.sorted = {q: np.array(v, dtype=np.float64) for q, v in cal["scores"].items()}
        self.cond = cond
        self.mu, self.sd = cal["global_mean"], cal["global_std"]
        # empirical reference distribution of C (each reference sample against its own K-set)
        ref_c = np.concatenate([self.calib_vec(q, v) for q, v in self.sorted.items()])
        self.phi = make_phi(cond, t, alpha)
        self.T = True if self.phi is not None else None
        if self.phi is not None:
            phi = self.phi(ref_c)
            self.m, self.s = float(phi.mean()), float(phi.std())
        self.info = dict(cond=cond, K=int(len(next(iter(self.sorted.values())))), ref_C_mean=float(ref_c.mean()),
                         ref_C_std=float(ref_c.std()), raw_mu=self.mu, raw_sd=self.sd)
        if cond in ("exp5", "exp10"):
            self.info.update(T={"exp5": 5.0, "exp10": 10.0}[cond])
        if cond in ("bon", "won", "hybrid"):
            self.info.update(t=t, alpha={"bon": 1.0, "won": 0.0}.get(cond, alpha))
        if self.phi is not None:
            self.info.update(phi_ref_mean=self.m, phi_ref_std=self.s)

    def calib_vec(self, q, r):
        s = self.sorted[q]
        lo = np.searchsorted(s, r, side="left"); hi = np.searchsorted(s, r, side="right")
        return (lo + 0.5 * (hi - lo)) / len(s)

    def __call__(self, qids, r):
        r = np.asarray(r, dtype=np.float64)
        C = np.array([self.calib_vec(q, np.array([x]))[0] for q, x in zip(qids, r)])
        if self.cond == "raw":
            R = ISQ12 * (r - self.mu) / self.sd + 0.5
        elif self.cond == "identity":
            R = C.copy()
        else:
            R = ISQ12 * (self.phi(C) - self.m) / self.s + 0.5
        return R, C


def seq_logprobs(model, ids, mask, pos, T, need_entropy=False):
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=T + 1, use_cache=False)
    logits = out.logits[:, :-1].float()
    tgt = ids[:, -T:]
    logp_all = F.log_softmax(logits, -1)
    lp = logp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1) if need_entropy else None
    return lp, ent


def critic_values(critic, ids, mask, pos, T):
    v = critic(input_ids=ids, attention_mask=mask, position_ids=pos).logits[..., 0].float()
    return v[:, -T - 1:-1]   # value of the state before each response token


def main():
    a = get_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForTokenClassification
    from peft import LoraConfig, get_peft_model
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out_dir = f"{SCR}/checkpoints/{a.run}"; os.makedirs(out_dir, exist_ok=True)
    log_dir = f"{PROJ}/logs/ppo/{a.run}"; os.makedirs(log_dir, exist_ok=True)
    rfn = RewardFn(a.cond, a.t, a.alpha)
    cfg = dict(vars(a), reward=rfn.info, policy=MODELS["policy"], critic_init=RM_DIR, rm=RM_DIR, gen=GEN)
    if a.cond == "raw":
        cfg["beta_eff_unnormalised"] = a.beta * rfn.sd / ISQ12
    elif rfn.T:
        cfg["beta_eff_unnormalised"] = a.beta * rfn.s / ISQ12
    json.dump(cfg, open(f"{log_dir}/config.json", "w"), indent=1)
    json.dump(cfg, open(f"{PROJ}/configs/ppo_{a.run}.json", "w"), indent=1)

    tok = AutoTokenizer.from_pretrained(MODELS["policy"]); tok.padding_side = "left"
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    base = AutoModelForCausalLM.from_pretrained(MODELS["policy"], dtype=torch.bfloat16).cuda()
    policy = get_peft_model(base, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    policy.print_trainable_parameters()
    policy.base_model.model.enable_input_require_grads()   # needed for gradient checkpointing with frozen embeddings
    critic = AutoModelForTokenClassification.from_pretrained(RM_DIR, num_labels=1, dtype=torch.float32).cuda()
    # Value head starts at zero (backbone from the RM): RM logits (mean ~1, sd ~2.4) are on a different scale
    # from the [0,1]-scaled rewards, which in the pilot made 93% of value updates hit the clip.
    torch.nn.init.zeros_(critic.score.weight)
    if critic.score.bias is not None:
        torch.nn.init.zeros_(critic.score.bias)
    critic.config.pad_token_id = tok.pad_token_id
    critic.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rm = RewardScorer()
    p_opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=a.critic_lr, weight_decay=0.0)

    exs = read_jsonl(f"{PROJ}/data/ppo.jsonl")
    order_rng = np.random.RandomState(a.seed)
    queue = []
    t_start = time.time()
    hist_f = open(f"{log_dir}/train_log.jsonl", "a")
    for step in range(1, a.steps + 1):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        if len(queue) < a.prompts_per_step:
            queue += list(order_rng.permutation(len(exs)))
        batch = [exs[i] for i in queue[:a.prompts_per_step]]; queue = queue[a.prompts_per_step:]
        batch = [e for e in batch for _ in range(a.samples_per_prompt)]
        # ---------------- rollout ----------------
        policy.eval(); policy.base_model.model.gradient_checkpointing_disable(); policy.config.use_cache = True
        enc = tok([prompt_text(tok, e) for e in batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = policy.generate(**enc, do_sample=True, temperature=GEN["temperature"], top_p=GEN["top_p"], top_k=0,
                                  max_new_tokens=GEN["max_new_tokens"], pad_token_id=tok.pad_token_id,
                                  repetition_penalty=1.0, min_p=None, typical_p=1.0, no_repeat_ngram_size=0,
                                  eos_token_id=list(eos_ids))
        P = enc.input_ids.shape[1]
        resp = gen[:, P:]
        T = resp.shape[1]
        rmask = torch.ones_like(resp)
        for i in range(resp.shape[0]):
            hits = [j for j, t in enumerate(resp[i].tolist()) if t in eos_ids]
            if hits:
                rmask[i, hits[0] + 1:] = 0
        texts = [tok.decode(resp[i][rmask[i].bool()], skip_special_tokens=True).strip() for i in range(len(batch))]
        t_gen = time.time() - t0
        r = rm.score(batch, texts)
        R, C = rfn([e["qid"] for e in batch], r)
        ids = gen; mask = torch.cat([enc.attention_mask, rmask], 1)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        # ---------------- old / ref logprobs, values ----------------
        old_lp, ref_lp, vals = [], [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(batch), a.micro):
                sl = slice(i, i + a.micro)
                old_lp.append(seq_logprobs(policy, ids[sl], mask[sl], pos[sl], T)[0])
                with policy.disable_adapter():
                    ref_lp.append(seq_logprobs(policy, ids[sl], mask[sl], pos[sl], T)[0])
                vals.append(critic_values(critic, ids[sl], mask[sl], pos[sl], T))
        old_lp, ref_lp, vals = torch.cat(old_lp), torch.cat(ref_lp), torch.cat(vals)
        m = rmask.float()
        kl_tok = (old_lp - ref_lp) * m
        rew = -a.beta * kl_tok
        last = (m.sum(1) - 1).long().clamp(min=0)
        Rt = torch.tensor(R, dtype=torch.float32, device="cuda")
        rew[torch.arange(len(batch)), last] += Rt
        # GAE (gamma = 1)
        adv = torch.zeros_like(rew); g = torch.zeros(len(batch), device="cuda")
        vals = vals * m
        for t in reversed(range(T)):
            m_next = m[:, t + 1] if t + 1 < T else torch.zeros_like(g)
            v_next = vals[:, t + 1] * m_next if t + 1 < T else torch.zeros_like(g)
            delta = rew[:, t] + v_next - vals[:, t]
            g = delta + a.lam * m_next * g
            adv[:, t] = g
        adv = adv * m
        ret = adv + vals
        am = (adv.sum() / m.sum()); av = ((adv - am) ** 2 * m).sum() / m.sum()
        adv_w = (adv - am) / (av.sqrt() + 1e-8) * m
        # ---------------- PPO updates ----------------
        policy.train(); policy.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy.config.use_cache = False
        critic.train()
        stats = {k: [] for k in ["pg_loss", "v_loss", "entropy", "clipfrac", "approx_kl", "p_gn", "c_gn", "vclipfrac"]}
        for ep in range(a.ppo_epochs):
            perm = torch.randperm(len(batch))
            for mb0 in range(0, len(batch), a.minibatch):
                mb = perm[mb0:mb0 + a.minibatch]
                ntok = m[mb].sum()
                for mi in range(0, len(mb), a.micro):
                    idx = mb[mi:mi + a.micro].cuda()
                    mm = m[idx]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lp, ent = seq_logprobs(policy, ids[idx], mask[idx], pos[idx], T, need_entropy=True)
                        ratio = torch.exp(lp - old_lp[idx])
                        A = adv_w[idx]
                        pg = torch.max(-A * ratio, -A * ratio.clamp(1 - a.clip, 1 + a.clip))
                        pg_loss = (pg * mm).sum() / ntok
                        pg_loss.backward()
                        v = critic_values(critic, ids[idx], mask[idx], pos[idx], T)
                        vc = vals[idx] + (v - vals[idx]).clamp(-a.vclip, a.vclip)
                        vl = 0.5 * torch.max((v - ret[idx]) ** 2, (vc - ret[idx]) ** 2)
                        v_loss = (vl * mm).sum() / ntok
                        v_loss.backward()
                    with torch.no_grad():
                        n = mm.sum()
                        stats["pg_loss"].append(pg_loss.item() * ntok.item() / n.item())
                        stats["v_loss"].append(v_loss.item() * ntok.item() / n.item())
                        stats["entropy"].append(((ent * mm).sum() / n).item())
                        stats["clipfrac"].append((((ratio - 1).abs() > a.clip).float() * mm).sum().item() / n.item())
                        stats["approx_kl"].append((0.5 * (lp - old_lp[idx]) ** 2 * mm).sum().item() / n.item())
                        stats["vclipfrac"].append((((v - vals[idx]).abs() > a.vclip).float() * mm).sum().item() / n.item())
                stats["p_gn"].append(torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0).item())
                stats["c_gn"].append(torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0).item())
                p_opt.step(); c_opt.step(); p_opt.zero_grad(set_to_none=True); c_opt.zero_grad(set_to_none=True)
        seq_kl = kl_tok.sum(1)
        rec = dict(step=step, rm_score=float(np.mean(r)), calibrated_C=float(np.mean(C)), reward=float(np.mean(R)),
                   kl_seq=float(seq_kl.mean()), kl_tok=float(kl_tok.sum() / m.sum()),
                   resp_len=float(m.sum(1).mean()), abstain_rate=float(np.mean([is_abstain(t) for t in texts])),
                   truncated_frac=float(np.mean([mk.all().item() for mk in rmask.bool()])),
                   **{k: float(np.mean(v)) for k, v in stats.items()},
                   value_mean=float((vals.sum() / m.sum())), return_mean=float(ret.sum() / m.sum()),
                   t_gen=t_gen, t_step=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   elapsed_min=(time.time() - t_start) / 60)
        hist_f.write(json.dumps(rec) + "\n"); hist_f.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if step == 1:
            with open(f"{log_dir}/sample_responses_step1.json", "w") as f:
                json.dump([dict(q=b["question"], a=t, r=float(x), C=float(c)) for b, t, x, c in zip(batch[:8], texts[:8], r[:8], C[:8])], f, indent=1)
        bad = (not math.isfinite(rec["pg_loss"])) or rec["kl_seq"] > a.kl_stop
        timeout = (time.time() - t_start) / 60 > a.max_minutes
        if step % a.save_every == 0 or step == a.steps or bad or timeout:
            policy.save_pretrained(f"{out_dir}/step_{step:03d}")
        if bad:
            log(f"PPO {a.run}: STOPPED at step {step} (instability: kl_seq={rec['kl_seq']:.2f}, pg_loss={rec['pg_loss']})", "ppo")
            break
        if timeout:
            log(f"PPO {a.run}: stopped at step {step} on time limit ({a.max_minutes} min)", "ppo")
            break
    log(f"PPO {a.run} done: {step} steps in {(time.time()-t_start)/60:.1f} min; last kl_seq={rec['kl_seq']:.2f} rm={rec['rm_score']:.3f} C={rec['calibrated_C']:.3f}", "ppo")


if __name__ == "__main__":
    main()
