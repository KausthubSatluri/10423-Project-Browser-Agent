# Browser-agent experiment summary

Infrastructure errors are reported separately and excluded from the success-rate denominator.
Paired comparisons use the latest record for each experiment/task/seed key.
Task step classes are never inferred; unlabeled tasks remain `unknown`.

| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|
| leaderboard+self_check | 378 | 247 | 0 | 60.5% | [56.6%, 64.2%] | 2.9754 | 0.0079 |
| leaderboard+short_history | 439 | 186 | 0 | 70.2% | [66.5%, 73.7%] | 1.0508 | 0.0024 |
