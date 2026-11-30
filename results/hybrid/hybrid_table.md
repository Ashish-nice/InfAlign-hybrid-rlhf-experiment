Selection by the reward model; win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.734 | 0.713 | 0.442 |
| Raw reward | 0.98 | 54.2 | 52.9 | 55.0 | 0.759 | 0.763 | 0.350 |
| Plain rank (identity) | 0.78 | 54.1 | 52.5 | 53.3 | 0.756 | 0.752 | 0.383 |
| exp(5u) | 2.15 | 55.6 | 56.2 | 53.3 | 0.806 | 0.789 | 0.300 |
| exp(10u) | 3.76 | 57.2 | 57.1 | 55.8 | 0.823 | 0.797 | 0.300 |
| BoN curve (t=8) | 2.80 | 55.5 | 55.0 | 54.2 | 0.790 | 0.770 | 0.342 |
| WoN curve (t=8) | 0.12 | 51.6 | 50.4 | 50.8 | 0.722 | 0.741 | 0.375 |
| Hybrid (alpha=0.5) | 1.22 | 55.1 | 52.9 | 50.4 | 0.786 | 0.742 | 0.392 |

Selection by the judge (oracle); win rate vs reference under the same procedure (%), final checkpoints

| Reward | KL | Single sample | Best-of-4 | Worst-of-4 | Grounded BoN-4 | Grounded WoN-4 | Halluc. WoN-4 |
|---|---|---|---|---|---|---|---|
| Reference (no RL) | 0.00 | 50.0 | 50.0 | 50.0 | 0.957 | 0.411 | 0.758 |
| Raw reward | 0.98 | 54.2 | 49.6 | 59.6 | 0.919 | 0.537 | 0.575 |
| Plain rank (identity) | 0.78 | 54.1 | 50.4 | 61.7 | 0.936 | 0.549 | 0.592 |
| exp(5u) | 2.15 | 55.6 | 50.8 | 61.7 | 0.942 | 0.589 | 0.542 |
| exp(10u) | 3.76 | 57.2 | 50.0 | 63.7 | 0.929 | 0.638 | 0.467 |
| BoN curve (t=8) | 2.80 | 55.5 | 49.2 | 61.7 | 0.915 | 0.585 | 0.508 |
| WoN curve (t=8) | 0.12 | 51.6 | 48.3 | 55.8 | 0.935 | 0.481 | 0.625 |
| Hybrid (alpha=0.5) | 1.22 | 55.1 | 51.2 | 61.3 | 0.943 | 0.583 | 0.542 |
