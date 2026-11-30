Selection by the reward model; win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.791 | 0.705 | 0.485 |
| Plain rank (identity) | 0.79 | 52.3 | 51.6 | 53.1 | 0.810 | 0.733 | 0.369 |
| BoN curve (t=8) | 2.78 | 54.2 | 51.3 | 56.7 | 0.796 | 0.781 | 0.305 |
| WoN curve (t=8) | 0.19 | 50.7 | 50.0 | 51.0 | 0.788 | 0.708 | 0.450 |
| Hybrid (alpha=0.5) | 1.30 | 53.7 | 51.4 | 57.1 | 0.802 | 0.789 | 0.302 |

Selection by the judge (oracle); win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.966 | 0.457 | 0.717 |
| Plain rank (identity) | 0.79 | 52.3 | 50.2 | 54.3 | 0.956 | 0.519 | 0.604 |
| BoN curve (t=8) | 2.78 | 54.2 | 49.5 | 59.0 | 0.945 | 0.580 | 0.524 |
| WoN curve (t=8) | 0.19 | 50.7 | 50.1 | 50.8 | 0.960 | 0.476 | 0.684 |
| Hybrid (alpha=0.5) | 1.30 | 53.7 | 50.3 | 57.3 | 0.956 | 0.556 | 0.558 |

Selection by the reward model, N = 8: win rate vs reference (%) / grounded score of the selected answer

| Reward | KL | Best-of-8 | Worst-of-8 | Grounded BoN | Grounded WoN | Halluc. WoN |
|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 0.806 | 0.682 | 0.528 |
| Plain rank (identity) | 0.79 | 51.6 | 53.2 | 0.828 | 0.710 | 0.405 |
| BoN curve (t=8) | 2.78 | 50.5 | 57.4 | 0.796 | 0.768 | 0.330 |
| WoN curve (t=8) | 0.19 | 49.3 | 50.0 | 0.794 | 0.675 | 0.508 |
| Hybrid (alpha=0.5) | 1.30 | 50.9 | 58.9 | 0.813 | 0.785 | 0.317 |

Selection by the reward model, N = 16: win rate vs reference (%) / grounded score of the selected answer

| Reward | KL | Best-of-16 | Worst-of-16 | Grounded BoN | Grounded WoN | Halluc. WoN |
|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 0.820 | 0.671 | 0.542 |
| Plain rank (identity) | 0.79 | 51.7 | 52.9 | 0.838 | 0.683 | 0.442 |
| BoN curve (t=8) | 2.78 | 51.7 | 58.8 | 0.810 | 0.756 | 0.350 |
| WoN curve (t=8) | 0.19 | 49.2 | 45.4 | 0.784 | 0.634 | 0.583 |
| Hybrid (alpha=0.5) | 1.30 | 50.0 | 59.6 | 0.815 | 0.769 | 0.342 |
