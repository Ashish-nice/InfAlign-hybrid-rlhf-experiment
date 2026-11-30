2026-11-29T01:17:35+05:30 [setup] User approved plan (answers: 1 yes, 2 yes, 3 pilot, 4 NLI labels, 5 no human sheet). Clock started.
2026-11-29T01:23:19 [data] data prep: {"rm": {"n": 400, "papers": 299, "unanswerable": 72, "mean_ctx_tokens": 1124.5525, "evidence_any_hit": 0.7547169811320755, "evidence_recall": 0.6601989118498554}, "ppo": {"n": 480, "papers": 380, "unanswerable": 96, "mean_ctx_tokens": 1124.1416666666667, "evidence_any_hit": 0.7146739130434783, "evidence_recall": 0.629989530397139}, "val": {"n": 100, "papers": 92, "unanswerable": 20, "mean_ctx_tokens": 1126.71, "evidence_any_hit": 0.7792207792207793, "evidence_recall": 0.6901051329622758}, "test": {"n": 120, "papers": 110, "unanswerable": 24, "mean_ctx_tokens": 1120.7, "evidence_any_hit": 0.84375, "evidence_recall": 0.7609623015873016}} overlap={"rm-val": 0, "rm-test": 0, "ppo-rm": 0, "ppo-val": 0, "ppo-test": 0, "test-val": 0}
2026-11-29T01:25:54 [gen] gen base: 3200 samples for 400 prompts from data/rm.jsonl in 31s -> /scratch/users/goel/infalign/gen/rmdata_rm.jsonl
2026-11-29T01:26:46 [gen] gen base: 800 samples for 100 prompts from data/val.jsonl in 8s -> /scratch/users/goel/infalign/gen/rmdata_val.jsonl
2026-11-29T01:27:10 [gen] gen base: 15360 samples for 480 prompts from data/ppo.jsonl in 107s -> /scratch/users/goel/infalign/gen/calib_ppo_K32.jsonl
2026-11-29T01:28:00 [gen] gen base: 480 samples for 120 prompts from data/test.jsonl in 5s -> /scratch/users/goel/infalign/gen/eval/E0_ref/test_n4.jsonl
2026-11-29T01:28:37 [rm] silver labels rm: 400 questions, 3348 candidates, 3412 pairs (abstain-involving 746); mean words chosen=22.1 rejected=33.0
2026-11-29T01:29:03 [rm] silver labels val: 100 questions, 852 candidates, 893 pairs (abstain-involving 174); mean words chosen=21.9 rejected=33.6
2026-11-29T01:29:43 [rm] RM training: 3412 train pairs, 893 val pairs, 428 steps; val acc before training=0.520
2026-11-29T01:36:19 [rm] RM epoch 1: val pairwise acc=0.774 by type={'answer': (0.7426981919332406, 719), 'abstain': (0.9022988505747126, 174)} (395s)
2026-11-29T01:42:55 [rm] RM epoch 2: val pairwise acc=0.779 by type={'answer': (0.7552155771905424, 719), 'abstain': (0.8793103448275862, 174)} (792s)
2026-11-29T01:43:28 [rm] RM validation: {"n_candidates": 852, "n_pairs": 893, "spearman_rm_vs_silver": 0.45709705182884575, "spearman_rm_vs_length_nonabstain": -0.30494228539182533, "spearman_silver_vs_length_nonabstain": -0.13288461113740904, "pairwise_acc": 0.7760358342665173, "pairwise_acc_answer": [0.7496522948539638, 719], "pairwise_acc_abstain": [0.8850574712643678, 174], "pairwise_acc_silver_gap_ge_0.5": [0.8833746898263027, 403], "acc_when_chosen_is_longer": [0.6008583690987125, 233]}
2026-11-29T01:47:16 [calib] calibration: K=32, 480 prompts, 15360 samples scored in 250s; global mean=1.041 std=2.369, within-prompt std=1.707, ties/prompt=4.58, ref abstain rate=0.071
2026-11-29T01:47:54 [eval] scored 480 samples from evaluation/samples/E0_ref__base.jsonl (adapter=None): mean RM=0.890, MC KL=0.000
2026-11-29T01:50:27+05:30 [ppo] Pilot (job 21153, 2 steps) found: (1) HF generate applied model-default repetition_penalty=1.1 (vLLM does not) -> fixed to 1.0 so PPO samples from pi exactly; (2) critic head from RM mis-scaled (vclipfrac 0.93) -> zero-init head, vclip 0.5. Step time ~48s, peak mem 21GB. Pilot cancelled; pilot logs kept in logs/ppo/pilot_E2.
2026-11-29T01:50:35+05:30 [ppo] Launched E1_raw and E2_identity: 72 steps x 64 rollouts (32 prompts x 2), save every 12, beta=0.05, lr=3e-5, seed 0.
2026-11-29T01:58 [ppo] FAILED RUN v1 (E1_raw job 21155, E2_identity job 21156), cancelled at step ~8-9. Reward hacking: abstention collapse (abstain rate 0.03 -> 0.92 in E1, -> 0.42 in E2; KL 6-8 nats in 8 steps). Diagnosis on cached reference samples: RM v1 scores abstentions ~4.4 regardless of answerability vs ~0.8 for answers. Cause: silver-label design (abstain-on-answerable 0.15/0.45 often beat real answers; abstain-on-unanswerable 0.9 = top score; reference policy rarely abstains so few counter-examples). Logs/configs kept in logs/ppo_v1_failed/.
2026-11-29T01:58 [rm] FIX (RM v2): add canonical "Unanswerable." candidate to every question; abstain silver = 0.0 if answerable and gold evidence is in the retrieved context, 0.35 if answerable but retrieval missed the evidence, 0.9 if unanswerable. Added abstention-exploit gate to RM validation (val split only). PPO for v2: lr 1e-5 (was 3e-5), beta 0.1 (was 0.05) to slow KL growth. Test set untouched by all of these decisions.
2026-11-29T01:58:40 [judge] judge: 452 new (qid,response) pairs to judge; 16 cached
2026-11-29T01:58:57 [rm] RM validation: {"n_candidates": 852, "n_pairs": 893, "spearman_rm_vs_silver": 0.45709705182884575, "spearman_rm_vs_length_nonabstain": -0.30494228539182533, "spearman_silver_vs_length_nonabstain": -0.13288461113740904, "pairwise_acc": 0.7760358342665173, "pairwise_acc_answer": [0.7496522948539638, 719], "pairwise_acc_abstain": [0.8850574712643678, 174], "pairwise_acc_silver_gap_ge_0.5": [0.8833746898263027, 403], "acc_when_chosen_is_longer": [0.6008583690987125, 233], "gate_abstain_beats_ref_answers_on_answerable_with_evidence": [0.99375, 60], "gate_mean_rm_abstain_minus_median_answer_answerable": 6.48929697672526, "abstain_beats_answers_on_unanswerable": [0.9777777777777779, 18]}
2026-11-29T02:00:43 [rm] silver labels rm: 400 questions, 3657 candidates, 4079 pairs (abstain-involving 1929); mean words chosen=22.6 rejected=23.6
2026-11-29T02:01:09 [rm] silver labels val: 100 questions, 927 candidates, 998 pairs (abstain-involving 428); mean words chosen=22.3 rejected=25.9
2026-11-29T02:01:35 [judge] judge: 452 judged in 37s, 0 JSON parse failures
2026-11-29T02:01:49 [rm] RM training: 4079 train pairs, 998 val pairs, 510 steps; val acc before training=0.460
2026-11-29T02:09:37 [rm] RM epoch 1: val pairwise acc=0.669 by type={'answer': (0.7263157894736842, 570), 'abstain': (0.5934579439252337, 428)} (468s)
2026-11-29T02:12:31+05:30 [rm] Pre-registered RM v2 gate (set before seeing v2 validation): on val answerable questions with evidence in context, 'Unanswerable.' must outrank < 50% of reference answers (v1: 99.4%); on unanswerable questions it should outrank > 50%.
2026-11-29T02:17:27 [rm] RM epoch 2: val pairwise acc=0.701 by type={'answer': (0.7298245614035088, 570), 'abstain': (0.6635514018691588, 428)} (937s)
2026-11-29T02:17:57 [rm] RM validation: {"n_candidates": 927, "n_pairs": 998, "spearman_rm_vs_silver": 0.33405019682155235, "spearman_rm_vs_length_nonabstain": -0.30460877340356896, "spearman_silver_vs_length_nonabstain": -0.13288461113740904, "pairwise_acc": 0.6963927855711423, "pairwise_acc_answer": [0.7228070175438597, 570], "pairwise_acc_abstain": [0.6612149532710281, 428], "pairwise_acc_silver_gap_ge_0.5": [0.684, 500], "acc_when_chosen_is_longer": [0.5384615384615384, 182], "gate_abstain_beats_ref_answers_on_answerable_with_evidence": [0.23819444444444443, 60], "gate_mean_rm_abstain_minus_median_answer_answerable": -1.3635600090026856, "abstain_beats_answers_on_unanswerable": [0.3103835978835979, 18]}
2026-11-29T02:22:08 [calib] calibration: K=32, 480 prompts, 15360 samples scored in 248s; global mean=-0.129 std=1.739, within-prompt std=1.245, ties/prompt=4.69, ref abstain rate=0.071
2026-11-29T02:22:32+05:30 [ppo] RM v2 gate: abstain-beats-answers on answerable-with-evidence = 0.238 (PASS, <0.5); on unanswerable = 0.310 (soft criterion NOT met: RM v2 under-rewards correct abstention). Val pairwise acc 0.696. Launched v2 E1_raw + E2_identity: 72 steps, lr 1e-5, beta 0.1, save every 12.
2026-11-29T02:22:46 [eval] scored 480 samples from evaluation/samples/E0_ref__base.jsonl (adapter=None): mean RM=-0.325, MC KL=0.000
2026-11-29T02:32:27+05:30 [ppo] Queued E4_exp10 (after E1) and E3_exp5 (after E2), same hyperparameters.
2026-11-29T03:17:23 [ppo] PPO E2_identity done: 72 steps in 54.4 min; last kl_seq=0.62 rm=0.741 C=0.697
2026-11-29T03:18:01 [ppo] PPO E1_raw done: 72 steps in 55.2 min; last kl_seq=1.01 rm=0.953 C=0.702
2026-11-29T03:50:06+05:30 [eval] queued eval_A=21163 (E1,E2 all 6 ckpts), eval_B=21164 (E3,E4), judge_all=21165
2026-11-29T04:12:35 [ppo] PPO E3_exp5 done: 72 steps in 54.9 min; last kl_seq=1.73 rm=1.434 C=0.798
2026-11-29T04:13:36 [ppo] PPO E4_exp10 done: 72 steps in 55.3 min; last kl_seq=3.29 rm=2.073 C=0.903
2026-11-29T04:14:32 [gen] gen E1_raw__step_012: 480 samples for 120 prompts from data/test.jsonl in 9s -> evaluation/samples/E1_raw__step_012.jsonl
2026-11-29T04:14:39 [gen] gen E1_raw__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E1_raw__step_024.jsonl
2026-11-29T04:14:44 [gen] gen E3_exp5__step_012: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E3_exp5__step_012.jsonl
2026-11-29T04:14:46 [gen] gen E1_raw__step_036: 480 samples for 120 prompts from data/test.jsonl in 8s -> evaluation/samples/E1_raw__step_036.jsonl
2026-11-29T04:14:51 [gen] gen E3_exp5__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E3_exp5__step_024.jsonl
2026-11-29T04:14:53 [gen] gen E1_raw__step_048: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E1_raw__step_048.jsonl
2026-11-29T04:14:58 [gen] gen E3_exp5__step_036: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E3_exp5__step_036.jsonl
2026-11-29T04:15:00 [gen] gen E1_raw__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E1_raw__step_060.jsonl
2026-11-29T04:15:04 [gen] gen E3_exp5__step_048: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E3_exp5__step_048.jsonl
2026-11-29T04:15:07 [gen] gen E1_raw__step_072: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E1_raw__step_072.jsonl
2026-11-29T04:15:12 [gen] gen E3_exp5__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E3_exp5__step_060.jsonl
2026-11-29T04:15:14 [gen] gen E2_identity__step_012: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E2_identity__step_012.jsonl
2026-11-29T04:15:18 [gen] gen E3_exp5__step_072: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E3_exp5__step_072.jsonl
2026-11-29T04:15:21 [gen] gen E2_identity__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E2_identity__step_024.jsonl
2026-11-29T04:15:26 [gen] gen E4_exp10__step_012: 480 samples for 120 prompts from data/test.jsonl in 8s -> evaluation/samples/E4_exp10__step_012.jsonl
2026-11-29T04:15:28 [gen] gen E2_identity__step_036: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E2_identity__step_036.jsonl
2026-11-29T04:15:32 [gen] gen E4_exp10__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E4_exp10__step_024.jsonl
2026-11-29T04:15:34 [gen] gen E2_identity__step_048: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E2_identity__step_048.jsonl
2026-11-29T04:15:41 [gen] gen E4_exp10__step_036: 480 samples for 120 prompts from data/test.jsonl in 8s -> evaluation/samples/E4_exp10__step_036.jsonl
2026-11-29T04:15:43 [gen] gen E2_identity__step_060: 480 samples for 120 prompts from data/test.jsonl in 9s -> evaluation/samples/E2_identity__step_060.jsonl
2026-11-29T04:15:47 [gen] gen E4_exp10__step_048: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E4_exp10__step_048.jsonl
2026-11-29T04:15:50 [gen] gen E2_identity__step_072: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E2_identity__step_072.jsonl
2026-11-29T04:15:54 [gen] gen E4_exp10__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E4_exp10__step_060.jsonl
2026-11-29T04:16:00 [gen] gen E4_exp10__step_072: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E4_exp10__step_072.jsonl
2026-11-29T04:17:07 [eval] scored 480 samples from evaluation/samples/E1_raw__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_012): mean RM=0.606, MC KL=0.574
2026-11-29T04:17:18 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_012): mean RM=0.813, MC KL=0.877
2026-11-29T04:18:18 [eval] scored 480 samples from evaluation/samples/E1_raw__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_024): mean RM=0.689, MC KL=0.645
2026-11-29T04:18:35 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_024): mean RM=1.266, MC KL=1.592
2026-11-29T04:19:36 [eval] scored 480 samples from evaluation/samples/E1_raw__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_036): mean RM=0.747, MC KL=0.830
2026-11-29T04:19:46 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_036): mean RM=1.266, MC KL=1.752
2026-11-29T04:20:48 [eval] scored 480 samples from evaluation/samples/E1_raw__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_048): mean RM=0.700, MC KL=0.663
2026-11-29T04:20:59 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_048): mean RM=1.139, MC KL=1.589
2026-11-29T04:22:03 [eval] scored 480 samples from evaluation/samples/E1_raw__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_060): mean RM=0.772, MC KL=0.663
2026-11-29T04:22:17 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_060): mean RM=1.308, MC KL=1.888
2026-11-29T04:23:17 [eval] scored 480 samples from evaluation/samples/E1_raw__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E1_raw/step_072): mean RM=0.972, MC KL=0.981
2026-11-29T04:23:32 [eval] scored 480 samples from evaluation/samples/E3_exp5__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E3_exp5/step_072): mean RM=1.499, MC KL=2.150
2026-11-29T04:24:29 [eval] scored 480 samples from evaluation/samples/E2_identity__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_012): mean RM=0.637, MC KL=0.597
2026-11-29T04:24:46 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_012): mean RM=1.328, MC KL=2.118
2026-11-29T04:25:40 [eval] scored 480 samples from evaluation/samples/E2_identity__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_024): mean RM=0.784, MC KL=0.645
2026-11-29T04:25:58 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_024): mean RM=1.488, MC KL=2.377
2026-11-29T04:27:00 [eval] scored 480 samples from evaluation/samples/E2_identity__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_036): mean RM=0.868, MC KL=0.709
2026-11-29T04:27:11 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_036): mean RM=1.751, MC KL=3.080
2026-11-29T04:28:13 [eval] scored 480 samples from evaluation/samples/E2_identity__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_048): mean RM=0.703, MC KL=0.551
2026-11-29T04:28:27 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_048): mean RM=1.845, MC KL=3.051
2026-11-29T04:29:27 [eval] scored 480 samples from evaluation/samples/E2_identity__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_060): mean RM=0.940, MC KL=0.744
2026-11-29T04:29:39 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_060): mean RM=1.579, MC KL=2.361
2026-11-29T04:30:42 [eval] scored 480 samples from evaluation/samples/E2_identity__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_072): mean RM=0.900, MC KL=0.778
2026-11-29T04:30:50 [eval] scored 480 samples from evaluation/samples/E4_exp10__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E4_exp10/step_072): mean RM=2.039, MC KL=3.758
2026-11-29T04:30:53 [judge] judge: 2943 new (qid,response) pairs to judge; 637 cached
2026-11-29T04:35:17 [judge] judge: 2943 judged in 204s, 1 JSON parse failures
2026-11-29T04:39:08+05:30 [report] DONE. results/results.csv, results/comparison_table.md, results/plots/*, report/REPORT.md written. Final adapters + RM v2 copied to models/ (scratch may be flushed). Wall clock from approval: 3.36 h.
2026-11-30T15:22:29+05:30 [endsem] Hybrid experiment launched: E5_hybrid (Phi=0.5*Phi_BoN+0.5*Phi_WoN, t=8) job 21338; E6_bon8 + E7_won8 sharing one GPU, job 21340 (21339 cancelled: memory request too large). Same data, RM v2, calibration cache, seed and PPO settings as E1-E4 (72 steps, lr 1e-5, beta 0.1).
2026-11-30T15:30:32+05:30 [endsem] queued eval_C=21347 + judge_C=21348 (E5 all 6 ckpts, after 21338); eval_D=21349 + judge_D=21350 (E6,E7, after 21340). Analysis: scripts/analyze_hybrid.py (BoN-4 and WoN-4 win rates vs reference, RM and oracle selection).
2026-11-30T16:18:22 [ppo] PPO E5_hybrid done: 72 steps in 55.2 min; last kl_seq=1.08 rm=0.984 C=0.721
2026-11-30T16:19:59 [gen] gen E5_hybrid__step_012: 480 samples for 120 prompts from data/test.jsonl in 8s -> evaluation/samples/E5_hybrid__step_012.jsonl
2026-11-30T16:20:06 [gen] gen E5_hybrid__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E5_hybrid__step_024.jsonl
2026-11-30T16:20:13 [gen] gen E5_hybrid__step_036: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E5_hybrid__step_036.jsonl
2026-11-30T16:20:20 [gen] gen E5_hybrid__step_048: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E5_hybrid__step_048.jsonl
2026-11-30T16:20:26 [gen] gen E5_hybrid__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E5_hybrid__step_060.jsonl
2026-11-30T16:20:33 [gen] gen E5_hybrid__step_072: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E5_hybrid__step_072.jsonl
2026-11-30T16:21:51 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_012): mean RM=0.737, MC KL=0.748
2026-11-30T16:23:03 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_024): mean RM=0.840, MC KL=0.935
2026-11-30T16:24:16 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_036): mean RM=0.869, MC KL=0.950
2026-11-30T16:25:32 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_048): mean RM=1.027, MC KL=0.998
2026-11-30T16:26:45 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_060): mean RM=1.129, MC KL=1.191
2026-11-30T16:27:58 [eval] scored 480 samples from evaluation/samples/E5_hybrid__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_072): mean RM=1.200, MC KL=1.222
2026-11-30T16:28:03 [judge] judge: 476 new (qid,response) pairs to judge; 3589 cached
2026-11-30T16:30:35 [judge] judge: 476 judged in 40s, 0 JSON parse failures
2026-11-30T16:32:04+05:30 [endsem] E5_hybrid evaluated (4 samples): final BoN-4 win 52.9%, WoN-4 50.4% vs plain rank 52.5% / 53.3% (CIs ~+-5 pts). Queued eval16=21401 (after judge_D): 16 answers/question, seed 41, for E0 and final E2/E5/E6/E7, to reduce evaluation noise and allow N up to 16.
2026-11-30T17:26:55 [ppo] PPO E7_won8 done: 72 steps in 123.1 min; last kl_seq=0.30 rm=0.326 C=0.567
2026-11-30T17:26:57 [ppo] PPO E6_bon8 done: 72 steps in 123.6 min; last kl_seq=2.73 rm=1.289 C=0.798
2026-11-30T17:28:35 [gen] gen E6_bon8__step_012: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E6_bon8__step_012.jsonl
2026-11-30T17:28:42 [gen] gen E6_bon8__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E6_bon8__step_024.jsonl
2026-11-30T17:28:49 [gen] gen E6_bon8__step_036: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E6_bon8__step_036.jsonl
2026-11-30T17:28:55 [gen] gen E6_bon8__step_048: 480 samples for 120 prompts from data/test.jsonl in 6s -> evaluation/samples/E6_bon8__step_048.jsonl
2026-11-30T17:29:02 [gen] gen E6_bon8__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E6_bon8__step_060.jsonl
2026-11-30T17:29:09 [gen] gen E6_bon8__step_072: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E6_bon8__step_072.jsonl
2026-11-30T17:29:16 [gen] gen E7_won8__step_012: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E7_won8__step_012.jsonl
2026-11-30T17:29:23 [gen] gen E7_won8__step_024: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E7_won8__step_024.jsonl
2026-11-30T17:29:30 [gen] gen E7_won8__step_036: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E7_won8__step_036.jsonl
2026-11-30T17:29:37 [gen] gen E7_won8__step_048: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E7_won8__step_048.jsonl
2026-11-30T17:29:45 [gen] gen E7_won8__step_060: 480 samples for 120 prompts from data/test.jsonl in 7s -> evaluation/samples/E7_won8__step_060.jsonl
2026-11-30T17:29:52 [gen] gen E7_won8__step_072: 480 samples for 120 prompts from data/test.jsonl in 8s -> evaluation/samples/E7_won8__step_072.jsonl
2026-11-30T17:31:12 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_012): mean RM=1.123, MC KL=1.940
2026-11-30T17:32:25 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_024): mean RM=1.239, MC KL=1.485
2026-11-30T17:33:37 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_036): mean RM=1.506, MC KL=2.208
2026-11-30T17:34:49 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_048): mean RM=1.450, MC KL=2.178
2026-11-30T17:36:00 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_060): mean RM=1.447, MC KL=2.046
2026-11-30T17:37:13 [eval] scored 480 samples from evaluation/samples/E6_bon8__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_072): mean RM=1.694, MC KL=2.799
2026-11-30T17:38:24 [eval] scored 480 samples from evaluation/samples/E7_won8__step_012.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_012): mean RM=0.285, MC KL=0.338
2026-11-30T17:39:37 [eval] scored 480 samples from evaluation/samples/E7_won8__step_024.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_024): mean RM=0.135, MC KL=0.275
2026-11-30T17:40:50 [eval] scored 480 samples from evaluation/samples/E7_won8__step_036.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_036): mean RM=0.187, MC KL=0.245
2026-11-30T17:42:02 [eval] scored 480 samples from evaluation/samples/E7_won8__step_048.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_048): mean RM=0.018, MC KL=0.242
2026-11-30T17:43:16 [eval] scored 480 samples from evaluation/samples/E7_won8__step_060.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_060): mean RM=0.129, MC KL=0.192
2026-11-30T17:44:28 [eval] scored 480 samples from evaluation/samples/E7_won8__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_072): mean RM=0.132, MC KL=0.119
2026-11-30T17:44:31 [judge] judge: 1009 new (qid,response) pairs to judge; 4104 cached
2026-11-30T17:47:43 [judge] judge: 1009 judged in 81s, 0 JSON parse failures
2026-11-30T17:48:42 [gen] gen base: 1920 samples for 120 prompts from data/test.jsonl in 13s -> evaluation16/samples/E0_ref__base.jsonl
2026-11-30T17:49:58 [gen] gen E2_identity__step_072: 1920 samples for 120 prompts from data/test.jsonl in 14s -> evaluation16/samples/E2_identity__step_072.jsonl
2026-11-30T17:50:14 [gen] gen E5_hybrid__step_072: 1920 samples for 120 prompts from data/test.jsonl in 16s -> evaluation16/samples/E5_hybrid__step_072.jsonl
2026-11-30T17:50:29 [gen] gen E6_bon8__step_072: 1920 samples for 120 prompts from data/test.jsonl in 15s -> evaluation16/samples/E6_bon8__step_072.jsonl
2026-11-30T17:50:47 [gen] gen E7_won8__step_072: 1920 samples for 120 prompts from data/test.jsonl in 18s -> evaluation16/samples/E7_won8__step_072.jsonl
2026-11-30T17:52:48 [eval] scored 1920 samples from evaluation16/samples/E0_ref__base.jsonl (adapter=None): mean RM=-0.206, MC KL=0.000
2026-11-30T17:56:45 [eval] scored 1920 samples from evaluation16/samples/E2_identity__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E2_identity/step_072): mean RM=0.910, MC KL=0.793
2026-11-30T18:00:43 [eval] scored 1920 samples from evaluation16/samples/E5_hybrid__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E5_hybrid/step_072): mean RM=1.211, MC KL=1.298
2026-11-30T18:04:42 [eval] scored 1920 samples from evaluation16/samples/E6_bon8__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E6_bon8/step_072): mean RM=1.766, MC KL=2.776
2026-11-30T18:08:44 [eval] scored 1920 samples from evaluation16/samples/E7_won8__step_072.jsonl (adapter=/scratch/users/goel/infalign/checkpoints/E7_won8/step_072): mean RM=0.329, MC KL=0.188
2026-11-30T18:08:45 [judge] judge: 4739 new (qid,response) pairs to judge; 5302 cached
2026-11-30T18:14:54 [judge] judge: 4739 judged in 321s, 1 JSON parse failures
2026-11-30T18:19:36+05:30 [endsem] 16-answer eval done (job 21401). Main result (RM selection): hybrid WoN-4 57.1% vs plain rank 53.1% (+4.0 [1.5,6.4]); BoN-4 all ~50-52%; hybrid ~ BoN-t8 at KL 1.30 vs 2.78; WoN-t8 barely trained (KL 0.19). Equal-KL fit (4-answer ckpts): hybrid-plain WoN-4 +0.1 [-3.0,3.3]. Report: report_endsem/, slides: presentation/rl_project_presentation_updated.pdf.
