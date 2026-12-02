# Browser-agent experiment summary

Infrastructure errors are reported separately and excluded from the success-rate denominator.
Paired comparisons use the latest record for each experiment/task/seed key.
Task step classes are never inferred; unlabeled tasks remain `unknown`.

| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|
| leaderboard | 439 | 186 | 0 | 70.2% | [66.5%, 73.7%] | 1.6123 | 0.0037 |
| leaderboard+change_note_prominent | 441 | 184 | 0 | 70.6% | [66.9%, 74.0%] | 1.7748 | 0.0040 |
| leaderboard+coordinates | 396 | 229 | 0 | 63.4% | [59.5%, 67.0%] | 2.0341 | 0.0051 |
| leaderboard+page_state | 453 | 172 | 0 | 72.5% | [68.8%, 75.8%] | 1.4185 | 0.0031 |
| leaderboard+planning | 428 | 197 | 0 | 68.5% | [64.7%, 72.0%] | 1.8761 | 0.0044 |
| leaderboard+positions_shapes | 504 | 121 | 0 | 80.6% | [77.4%, 83.5%] | 1.7243 | 0.0034 |
| leaderboard+reduced_page | 355 | 270 | 0 | 56.8% | [52.9%, 60.6%] | 1.5970 | 0.0045 |
| leaderboard+short_history+positions_shapes | 490 | 135 | 0 | 78.4% | [75.0%, 81.4%] | 0.8564 | 0.0017 |
| leaderboard+think_history | 449 | 176 | 0 | 71.8% | [68.2%, 75.2%] | 1.1752 | 0.0026 |
| leaderboard+think_history+page_state+positions_shapes | 529 | 96 | 0 | 84.6% | [81.6%, 87.3%] | 1.0844 | 0.0020 |
