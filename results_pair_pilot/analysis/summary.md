# Browser-agent experiment summary

Infrastructure errors are reported separately and excluded from the success-rate denominator.
Paired comparisons use the latest record for each experiment/task/seed key.
Task step classes are never inferred; unlabeled tasks remain `unknown`.

| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|
| leaderboard+coordinates+self_check | 76 | 49 | 0 | 60.8% | [52.0%, 68.9%] | 0.9767 | 0.0129 |
| leaderboard+coordinates+short_history | 97 | 28 | 0 | 77.6% | [69.5%, 84.0%] | 0.3010 | 0.0031 |
| leaderboard+planning+self_check | 79 | 46 | 0 | 63.2% | [54.5%, 71.1%] | 0.5681 | 0.0072 |
| leaderboard+planning+short_history | 101 | 24 | 0 | 80.8% | [73.0%, 86.7%] | 0.4472 | 0.0044 |
| leaderboard+self_check+short_history | 79 | 46 | 0 | 63.2% | [54.5%, 71.1%] | 0.2862 | 0.0036 |
