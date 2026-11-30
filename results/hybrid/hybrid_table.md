Selection by the reward model; win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.734 | 0.713 | 0.442 |
| Raw reward | 0.98 | 54.2 | 52.9 | 55.0 | 0.759 | 0.763 | 0.350 |
| Plain rank (identity) | 0.78 | 54.1 | 52.5 | 53.3 | 0.756 | 0.752 | 0.383 |
| exp(5u) | 2.15 | 55.6 | 56.2 | 53.3 | 0.806 | 0.789 | 0.300 |
| exp(10u) | 3.76 | 57.2 | 57.1 | 55.8 | 0.823 | 0.797 | 0.300 |

Selection by the judge (oracle); win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.957 | 0.411 | 0.758 |
| Raw reward | 0.98 | 54.2 | 49.6 | 59.6 | 0.919 | 0.537 | 0.575 |
| Plain rank (identity) | 0.78 | 54.1 | 50.4 | 61.7 | 0.936 | 0.549 | 0.592 |
| exp(5u) | 2.15 | 55.6 | 50.8 | 61.7 | 0.942 | 0.589 | 0.542 |
| exp(10u) | 3.76 | 57.2 | 50.0 | 63.7 | 0.929 | 0.638 | 0.467 |
