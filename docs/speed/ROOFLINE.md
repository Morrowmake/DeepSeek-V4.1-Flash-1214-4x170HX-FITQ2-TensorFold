# Interpreting the hardware limits

[Measured] Calibration on the four-card host gave 1,609.3 GB/s HBM reads per rank, 5.93 GB/s active PCIe throughput, 370.6 INT8 TOPS and 163.4 BF16 TFLOPS per GPU. Each CMP 170HX ran at a 180 W limit.

[Estimated] The model counts the minimum routed expert set, ideal reuse across rows and a context-dependent index scan. For speculative execution it charges actual proposal rows and neural passes. For decode it takes the longest of the memory, matrix and index work times, then adds transfer time and startup costs for the observed forwards. This gives a workload-specific reference. Actual overlap, expert imbalance and scheduling can change the result.

[Calculated] The share is the observed token rate divided by the corresponding topology estimate. Cold prefill uses the same prompt lengths as the [results](RESULTS.md). Decode covers only eligible graph replay windows for ordinary prose generation. The 1M decode rows use a shared prefix.

| Workload | Observed tokens/s [calculated] | Topology tokens/s [estimated] | Share [calculated] |
|---|---:|---:|---:|
| Prefill 4K | 7,243.4 | 12,995.2 | 55.7% |
| Prefill 16K | 8,862.9 | 13,453.1 | 65.9% |
| Prefill 64K | 10,721.6 | 19,712.8 | 54.4% |
| Prefill 256K | 10,849.9 | 22,658.1 | 47.9% |
| Prefill 1M | 10,218.7 | 26,508.9 | 38.5% |
| Decode 4K, 2 users | 221.0 | 479.6 | 46.1% |
| Decode 4K, 4 users | 370.5 | 890.7 | 41.6% |
| Decode 4K, 8 users | 587.4 | 1,558.9 | 37.7% |
| Decode 4K, 16 users | 853.8 | 2,494.5 | 34.2% |
| Decode 64K, 16 users | 809.9 | 2,479.2 | 32.7% |
| Decode 1M, 16 users | 856.9 | 2,207.0 | 38.8% |

[Calculated] Across 603 modeled comparisons, the highest share was 70.18%. None reached 90%. Client wall throughput includes additional work, so compare it with other wall measurements.
