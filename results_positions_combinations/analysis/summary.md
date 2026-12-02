# Browser-agent experiment summary

Infrastructure errors are reported separately and excluded from the success-rate denominator.
Paired comparisons use the latest record for each experiment/task/seed key.
Task step classes are never inferred; unlabeled tasks remain `unknown`.

| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|
| leaderboard+planning+short_history+positions_boxes | 111 | 20 | 0 | 84.7% | [77.6%, 89.9%] | 0.5738 | 0.0052 |
| leaderboard+planning+short_history+positions_shapes | 484 | 141 | 0 | 77.4% | [74.0%, 80.5%] | 2.0275 | 0.0042 |
