# How fast is the local service?

A reviewer can score a list in one request and explain only the accounts they open. On the measured host, a batch of 100 took 39 ms at the median. Scoring those accounts individually would require 100 round trips. The first explanation took **17.5 seconds**, so allow time for initialization during a demo.

## Loopback measurements

[Recorded results](../reports/benchmark.json) · [Benchmark code](../scripts/benchmark.py) · [Model card](model_card.md)

| Route | Rows per call | Concurrent clients | Timed calls | First call (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Rows/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| /predict | 1 | 1 | 100 | 1,254.38 | 23.59 | 36.80 | 39.48 | 40.62 |
| /predict | 1 | 4 | 100 | 27.80 | 103.41 | 232.50 | 253.36 | 34.34 |
| /predict/batch | 100 | 1 | 50 | 35.91 | 39.31 | 101.13 | 133.37 | 2,174.31 |
| /explain | 1 | 1 | 30 | 17,507.39 | 36.03 | 67.26 | 81.84 | 25.26 |

Run `python -m scripts.benchmark` after bootstrap, with port 8197 free. The script starts one Uvicorn process, waits for liveness, runs the cases in order and stops it. The first request of each case is excluded from percentiles and throughput. Only the first prediction begins with an unloaded model. All 280 timed calls returned HTTP 200. Four concurrent clients increased latency and reduced throughput on this host.

These measurements used Python 3.12.14 on Linux with a two-CPU quota, the balanced logistic release and a repeated synthetic record. The client used local HTTP and skipped drift collection via `X-Demo`. Timings predate removal of the training dependency from the serving image. Small samples, shared compute, repeated inputs and the absence of network, authentication and production traffic limit generalization. Rebenchmark the target environment before setting latency objectives.

## Why wait for 200 rows?

The service compares recent values with training-bin counts for the active model. It adds 0.5 to each bin before normalizing counts and calculating population stability index (PSI). Each cell below is the percentage of 10,000 independent simulated windows with PSI ≥ 0.15. The generator used seed 42. A 15% shift puts 15% of probability mass in the highest bin and draws the other 85% from the training distribution.

| Feature | 20 rows, unchanged | 200 rows, unchanged | 200 rows, 15% shift | 200 rows, 30% shift |
|---|---:|---:|---:|---:|
| Monthly charges | 89.85% | 0.04% | 66.45% | 100% |
| Tenure | 90.25% | 0.06% | 61.46% | 100% |

Twenty rows gave frequent alerts under unchanged conditions. Waiting for 200 trades detection speed for fewer false alarms. At one eligible row per minute, the initial window takes 3 hours and 20 minutes to fill. Live windows overlap and batch scoring checks the final window once per request. These simulations cannot estimate daily incident counts. A shift warrants checking the input feed and customer mix, then evaluating performance when new outcomes arrive.
