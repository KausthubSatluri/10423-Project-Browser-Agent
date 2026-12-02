# Browser-agent experiment summary

Infrastructure errors are reported separately and excluded from the success-rate denominator.
Paired comparisons use the latest record for each experiment/task/seed key.
Task step classes are never inferred; unlabeled tasks remain `unknown`.

| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|
| leaderboard | 439 | 186 | 0 | 70.2% | [66.5%, 73.7%] | 1.6123 | 0.0037 |
| leaderboard+positions_shapes | 504 | 121 | 0 | 80.6% | [77.4%, 83.5%] | 1.7243 | 0.0034 |
| leaderboard+think_history | 449 | 176 | 0 | 71.8% | [68.2%, 75.2%] | 1.1752 | 0.0026 |
