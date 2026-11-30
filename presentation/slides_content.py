"""Content of the added / updated slides (QASPER real-model experiment). Numbers are read from results files."""
import json, os
import pandas as pd
import slidekit as K

P = "/nfs_home/users/goel/experiments/InfAlign_with_BoN"
R4 = f"{P}/results/hybrid"          # 4 answers / question, all checkpoints
R16 = f"{P}/results/hybrid16"       # 16 answers / question, final checkpoints (main table)
INSERT_AFTER = 27                   # after original slide 28 (end of the simulation results)

NAMES = {"E0_ref": "Reference (no RL)", "E1_raw": "Raw reward", "E2_identity": "Plain rank", "E3_exp5": "exp(5u)",
         "E4_exp10": "exp(10u)", "E5_hybrid": "Hybrid (α = 0.5)", "E6_bon8": "BoN (t = 8)", "E7_won8": "WoN (t = 8)"}


def final(rdir):
    d = pd.read_csv(f"{rdir}/hybrid_final.csv")
    return d[d["select"] == "rm"]


def g(d, c, n, proc, col="winrate"):
    x = d[(d.condition == c) & (d.N == n) & (d.procedure == proc)]
    return float(x[col].iloc[0])


def pct(x):
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- new slides (section inside "Results")
def s_why(page):
    K.html(page, (10, 34, 352, 250), """
<p><b>Limitation of the simulation:</b> no language model was trained, the judge was a made-up quality score.</p>
<p><b>New experiment:</b> train a real model with PPO on each reward and measure Best-of-4 and Worst-of-4 with an independent judge.</p>
<ul>
<li>Task: <b>QASPER</b>, questions about NLP papers answered from retrieved passages of the paper.</li>
<li>“Quality” = <b>groundedness</b>: share of an answer's claims supported by the paper. Best-of-N is a common way to cut hallucinations; the worst of N is the most hallucinated answer resampling can surface.</li>
<li>Same data, reward model, calibration and PPO settings as our earlier InfAlign pilot on QASPER; only the reward curve changes.</li>
<li>New runs: <span class=red>hybrid (α = 0.5, t = 8)</span>, pure BoN curve (t = 8), pure WoN curve (t = 8). Compared with plain rank, raw reward, exp(5u), exp(10u) and the reference.</li>
</ul>""")


def s_setup(page):
    K.html(page, (10, 34, 352, 252), """
<table>
<tr><th>Item</th><th>Setting</th></tr>
<tr><td>Policy</td><td>Qwen2.5-1.5B-Instruct (no SFT), LoRA rank 32;<br>reference = the frozen base model</td></tr>
<tr><td>Reward model</td><td>Qwen2.5-0.5B, Bradley–Terry on 4,079 silver pairs<br>(NLI-scored groundedness); held-out accuracy 0.70</td></tr>
<tr><td>Calibration</td><td>K = 32 reference answers per training prompt</td></tr>
<tr><td>Reward curves</td><td>u, Φ<sub>BoN</sub>, Φ<sub>WoN</sub>, hybrid α = 0.5 (t = 8), each std-matched</td></tr>
<tr><td>PPO</td><td>β = 0.1, 72 steps × 64 answers, lr 1e-5, same seed</td></tr>
<tr><td>Data</td><td>480 training prompts; 120 held-out test questions<br>(paper-disjoint splits)</td></tr>
<tr><td>Judge</td><td>Qwen2.5-7B, claim-level check against the paper;<br>never used for training or selection</td></tr>
<tr class=last><td>Compute</td><td>One A100 per run (about 1 hour); 2 GPUs max</td></tr>
</table>""")


def s_eval(page):
    K.html(page, (10, 34, 352, 252), """
<ul>
<li>Sample answers per test question from each trained model: 4 at every checkpoint, and <b>16</b> at the final checkpoint for the main comparison.</li>
<li><b>Best-of-N</b>: the answer the reward model scores highest. <b>Worst-of-N</b>: the one it scores lowest. Computed exactly over all subsets of the sampled answers.</li>
<li><b>Win rate vs. the reference</b> under the same procedure, judged by the grounded score (ties count half), as in the paper and the simulation.</li>
<li>Also: grounded score and hallucination rate of the selected answer, KL from the reference, 95% bootstrap intervals over the 120 questions.</li>
<li>Secondary check: selection by the judge instead of the reward model (“oracle”, like the simulation's main tables).</li>
</ul>""")


SLOTS = {}   # filled by results slides at build time


def s_table(page):
    d = final(R16) if os.path.exists(f"{R16}/hybrid_final.csv") else final(R4)
    rows = ""
    order = [c for c in ["E0_ref", "E2_identity", "E6_bon8", "E7_won8", "E5_hybrid"] if c in set(d.condition)]
    for i, c in enumerate(order):
        cls = " class=last" if i == len(order) - 1 else ""
        rows += (f"<tr{cls}><td>{NAMES[c]}</td><td class=c>{g(d, c, 1, 'best', 'kl'):.2f}</td><td class=c>{pct(g(d, c, 1, 'best'))}</td>"
                 f"<td class=c>{pct(g(d, c, 4, 'best'))}</td><td class=c>{pct(g(d, c, 4, 'worst'))}</td></tr>")
    K.html(page, (10, 34, 352, 150), f"""<table>
<tr><th>Reward</th><th class=c>KL</th><th class=c>Single</th><th class=c>Best-of-4</th><th class=c>Worst-of-4</th></tr>{rows}</table>
<p class=small>Win rate vs. reference (%), final checkpoints, selection by the reward model, 16 answers per question.</p>""")
    K.html(page, (10, 152, 352, 254), SLOTS.get("table_text", ""))


def s_plane(page):
    img = f"{R4}/plots/bon_vs_won_plane.png"
    page.insert_image((40, 32, 322, 228), filename=img, keep_proportion=True)
    K.html(page, (10, 230, 352, 255), SLOTS.get("plane_text", ""))


def s_shares(page):
    K.html(page, (10, 34, 352, 254), SLOTS.get("shares_html", ""))


def s_takeaways(page):
    K.block(page, 36, 150, "What the real-model test shows", SLOTS.get("take_html", ""))
    K.block(page, 160, 252, "Caveats", SLOTS.get("caveat_html", ""), alert=True)


NEW_SLIDES = [
    ("Real-model test: training on QASPER", s_why),
    ("Real-model test: setup", s_setup),
    ("Real-model test: how we evaluate", s_eval),
    ("QASPER: win rates at the final checkpoint", s_table),
    ("QASPER: Best-of-4 vs. Worst-of-4 trade-off", s_plane),
    ("QASPER vs. simulation: the same summaries", s_shares),
    ("QASPER: what we learn", s_takeaways),
]


# ---------------------------------------------------------------- replaced original slides
def r_talk(page):
    K.block(page, 30, 74, "Problem", "Language models are trained to give <span class=red>one good answer</span>, but deployed systems often <span class=red>sample several answers and keep one</span>.")
    K.block(page, 80, 124, "Prior work: InfAlign (Balashankar et al., ICML 2025)", "Know the selection rule? Train with a <span class=red>reshaped reward</span> that matches it: one shape for Best-of-N, another for Worst-of-N.")
    K.block(page, 130, 174, "Our question", "A real system may face <span class=red>both</span> uses. Can <span class=red>one blended reward</span> cover both, and at what cost?")
    K.block(page, 180, 254, "Headline results", SLOTS.get("headline_html", ""), alert=True)


def r_limits(page):
    K.html(page, (10, 34, 352, 254), SLOTS.get("limits_html", ""))


FUTURE_HTML = """
<ul>
<li><span class=red>Theory for the hybrid</span> (what the paper did for BoN and WoN separately, we will do for the hybrid):
<ul>
<li>derive the <b>coupled optimality equations</b> for the hybrid procedure (a mix of Best-of-N and Worst-of-N);</li>
<li>find the <b>fixed-point transformation</b> that gives the optimal solution (like the paper's bon_fp and won_fp);</li>
<li>then a <b>simple, good-enough approximation</b> to it, as the paper does with e<sup>tu</sup> for BoN and −e<sup>−tu</sup> for WoN.</li>
</ul></li>
<li>Sweep the noise level and N to see how the best α changes.</li>
<li>Choose α from a stated mix of users and attackers on held-out settings, e.g. maximise a weighted score.</li>
<li>Real-model follow-up: several seeds, a β sweep for matched-KL curves, a stronger, human-validated reward model, larger N.</li>
<li>Try other procedures: majority vote, median-of-N, adaptive sampling.</li>
<li>Survey the literature to see what is already covered.</li>
</ul>"""


def r_future(page):
    K.html(page, (10, 34, 352, 254), SLOTS.get("future_html", FUTURE_HTML))


def r_summary(page):
    K.html(page, (10, 34, 352, 254), SLOTS.get("summary_html", ""))


def r_repro(page):
    K.html(page, (10, 34, 352, 254), SLOTS.get("repro_html", ""))


REPLACE = {
    3: ("The talk in one slide", r_talk),
    32: ("Limitations", r_limits),
    33: ("Future work (not done in this project)", r_future),
    35: ("Summary", r_summary),
    36: ("Reproducibility and references", r_repro),
}


# ================================================================ final content (16-answer evaluation is the main result)
def s_table(page):
    d = final(R16)
    rows = ""
    order = ["E0_ref", "E2_identity", "E6_bon8", "E7_won8", "E5_hybrid"]
    for i, c in enumerate(order):
        cls = " class=last" if i == len(order) - 1 else ""
        b = "<b>" if c == "E5_hybrid" else ""; eb = "</b>" if b else ""
        rows += (f"<tr{cls}><td>{b}{NAMES[c]}{eb}</td><td class=c>{g(d, c, 1, 'best', 'kl'):.2f}</td><td class=c>{pct(g(d, c, 1, 'best'))}</td>"
                 f"<td class=c>{pct(g(d, c, 4, 'best'))}</td><td class=c>{b}{pct(g(d, c, 4, 'worst'))}{eb}</td><td class=c>{b}{pct(g(d, c, 16, 'worst'))}{eb}</td></tr>")
    K.html(page, (10, 33, 352, 128), f"""<table>
<tr><th>Reward</th><th class=c>KL</th><th class=c>Single</th><th class=c>Best-of-4</th><th class=c>Worst-of-4</th><th class=c>Worst-of-16</th></tr>{rows}</table>
<p class=tiny>Win rate vs. reference under the same procedure, judged by groundedness. Final checkpoints, 16 answers per question, Best/Worst picked by the reward model.</p>""")
    K.html(page, (10, 132, 352, 254), """<ul>
<li><b>Best-of-N:</b> every reward stays at 50–52%. The reference's reward-picked best answer is already as grounded (the reward model is a weak selector).</li>
<li><b>Worst-of-N:</b> hybrid vs. plain rank <span class=red>+4.0 points</span> at Worst-of-4 (95% CI [1.5, 6.4]), +6.7 [0.4, 12.9] at Worst-of-16. Worst-of-4 hallucination rate 0.30 vs. 0.37 (reference 0.49).</li>
<li>Hybrid ≈ pure BoN curve on every procedure, at <b>less than half the KL</b> (1.30 vs. 2.78). The pure WoN curve barely moved the model (KL 0.19).</li>
</ul>""")


def s_plane(page):
    page.insert_image((8, 31, 355, 156), filename=f"{R16}/plots/winrate_vs_N.png", keep_proportion=True)
    K.html(page, (10, 160, 352, 254), """<ul>
<li>As N grows, the hybrid's Worst-of-N advantage grows (57.1% at N = 4, 58.9% at 8, 59.6% at 16); plain rank stays near 53%.</li>
<li>No reward moves Best-of-N away from 50%: the selection signal, not the training reward, is the bottleneck there.</li>
<li>Shaded bands: 95% bootstrap intervals over the 120 test questions.</li>
</ul>""")


def s_shares(page):
    K.html(page, (10, 33, 352, 254), """<table>
<tr><th>Quantity (points)</th><th class=c>Simulation<br>(no noise)</th><th class=c>QASPER<br>(real model)</th></tr>
<tr><td>BoN reward vs. plain rank, Best-of-4</td><td class=c>+4.0</td><td class=c>−0.3</td></tr>
<tr><td>BoN reward vs. plain rank, Worst-of-4</td><td class=c>−16.6</td><td class=c>+3.6 [0.6, 6.6]</td></tr>
<tr><td>Hybrid vs. plain rank, Best-of-4</td><td class=c>+3.5</td><td class=c>−0.1 [−1.9, 1.5]</td></tr>
<tr><td>Hybrid vs. plain rank, Worst-of-4</td><td class=c>−6.9</td><td class=c>+4.0 [1.5, 6.4]</td></tr>
<tr><td>Hybrid vs. plain rank, 50/50 score</td><td class=c>−1.6</td><td class=c>+1.9 [0.4, 3.5]</td></tr>
<tr class=last><td>Hybrid beats plain rank when the<br>Best-of-4 share w is…</td><td class=c>above 0.66</td><td class=c>below 0.97</td></tr>
</table>
<ul>
<li>The trade-off the hybrid was built for (a BoN reward that <span class=red>hurts</span> Worst-of-N) did not appear on QASPER: the BoN-shaped reward helped the tail.</li>
<li>So the “share of BoN gain kept / WoN gap recovered” summaries are not defined here; we report the raw differences instead.</li>
</ul>""")


TAKE = """<ul>
<li>No reward improves reward-model-picked Best-of-N: a weak reward model at the top of the ranking leaves nothing to amplify.</li>
<li>The hybrid gives the <span class=red>best Worst-of-N protection</span> (tied with pure BoN) and beats plain rank on a balanced workload.</li>
<li>It matches pure BoN at less than half the KL; the pure WoN curve hardly trains under the same β.</li>
</ul>"""
CAVEAT = """<ul>
<li>One seed, one β: rewards end at different KL. At equal KL (noisier 4-answer checkpoints) the hybrid's edge over plain rank disappears.</li>
<li>Reward model trained on automatic labels (accuracy 0.70); 7B LLM judge not checked by humans; 1.5B model, 120 test questions.</li>
</ul>"""


def s_takeaways(page):
    K.block(page, 34, 146, "What the real-model test shows", TAKE)
    K.block(page, 154, 252, "Caveats", CAVEAT, alert=True)


NEW_SLIDES = [
    ("Real-model test: training on QASPER", s_why),
    ("Real-model test: setup", s_setup),
    ("Real-model test: how we evaluate", s_eval),
    ("QASPER: win rates at the final checkpoint", s_table),
    ("QASPER: win rate as N grows", s_plane),
    ("QASPER vs. simulation", s_shares),
    ("QASPER: what we learn", s_takeaways),
]

SLOTS["headline_html"] = ("<b>Simulation:</b> hybrid keeps ~99% of the BoN gain and recovers half the WoN loss, but plain rank wins a 50/50 workload. "
                          "<b>Real model (PPO, QASPER):</b> hybrid gives the best Worst-of-N protection (+4 points over plain rank), "
                          "equal to pure BoN at half the KL; not yet separable from the extra KL.")
SLOTS["limits_html"] = """<ul>
<li><b>Simulation:</b> exact optimal policy for a table of probabilities, not PPO; made-up quality score as the judge; smooth, tie-free theory.</li>
<li><b>Real model:</b> one seed and one β, so the rewards end at different KL; 1.5B model, 120 test questions; reward model trained on automatic (NLI) labels, accuracy 0.70.</li>
<li><b>Judge:</b> a 7B language model, not validated against human labels.</li>
<li><b>Worst-of-N</b> is picked by the reward model, a proxy for a real attacker (judge-picked results agree).</li>
<li><b>Narrow settings:</b> t = 8; α = 0.5 fixed in advance; the α sweep is post hoc and simulation-only; N ≤ 16.</li>
<li><b>Novelty not checked.</b> We have not surveyed related work, so we do not claim the idea is new.</li>
</ul>"""
SLOTS["summary_html"] = """<ul>
<li>Models are trained for one sample, but served with Best-of-N and attacked with Worst-of-N.</li>
<li>InfAlign reshapes the rank-based reward per procedure; we blend its two curves into a hybrid with one dial α.</li>
<li><b>Simulation:</b> α = 0.5 keeps ~99% of the BoN gain and recovers ~half its Worst-of-4 loss, but plain rank wins a balanced workload.</li>
<li><b>Real model</b> (Qwen2.5-1.5B, PPO, QASPER): no reward changes Best-of-N; the hybrid gives the best Worst-of-N protection (57.1% vs. 53.1% at Worst-of-4), equal to pure BoN at half the KL, and beats plain rank on a balanced workload. Not yet separable from its larger KL.</li>
<li><b>Next:</b> theory for the hybrid (coupled equations, fixed point, simple approximation); β sweep and seeds; a stronger reward model.</li>
</ul>"""
SLOTS["repro_html"] = """<p><b>Reproducibility.</b> Simulation: five notebook cells (reward curves, exact formulas, tabular simulation with 20 seeds, GPT-2 check, α sweep); all win rates at KL = 1, ties count half. Real-model experiment: code, configs, logs, samples, judge labels and results at <span class=blue>github.com/Ashish-nice/InfAlign-hybrid-rlhf-experiment</span> (scripts/ppo.py --cond hybrid; scripts/analyze_hybrid.py).</p>
<p><b>References</b></p>
<p class=small>A. Balashankar et al., InfAlign: Inference-aware language model alignment, ICML 2025, arXiv:2412.19792.<br>
M. G. Azar et al., A general theoretical paradigm to understand learning from human preferences (IPO), 2023.<br>
L. Gui et al., BoNBoN alignment for large language models and the sweetness of best-of-n sampling, 2024.<br>
P. G. Sessa et al., BOND: Aligning LLMs with best-of-n distillation, 2024.<br>
A. Beirami et al., Theoretical guarantees on the best-of-n alignment policy, 2024.<br>
J. Hughes et al., Best-of-N jailbreaking, 2024.<br>
P. Dasigi et al., A dataset of information-seeking questions and answers anchored in research papers (QASPER), NAACL 2021.<br>
J. Schulman et al., Proximal policy optimization algorithms, 2017.</p>"""
