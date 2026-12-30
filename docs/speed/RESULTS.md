# Serving measurements

[Measured] DeepSeek-V4.1-Flash-1214, FITQ 2.60 bpw with the `fq4` DSpark drafter (`49` shards, `175.67 GiB` GPU weights + `138.76 GiB` host Engram), four CMP 170HX cards at `180 W` each (`0` ECC across all runs).

## Default launch profile (`CONTEXT=524288`, `ROWS_CAP=16`, `TF_DSV41_GRAPHS_MAX=128`, `CONCURRENT_DRAFT=1`, `DRAFT_1AG=1`, `TF_DSV41_CALIB=zig`)

[Measured] Benchmark of the exact shipped launch configuration (`524,288` default per-request context, `3,145,728` pooled KV tokens, `16` slots, `WKV_COMPACT=1`, `GUMBEL_DIRECT=1`, `EDIT_LEARNER=1`, `SESSION_RAM_MIB=8192`, `56.9 GiB/GPU`). Boot calibration (`TF_DSV41_CALIB=zig`) measured `verify 1 / 16 rows = 8.25 / 18.77 ms` and `INT8` draft pass `1.82–1.87 ms` (`-21.8%` vs `BF16` `2.32 ms`).

### Cold prefill (`sparkDash` + `1M` needle, `0` cached tokens)

| Context | Prompt tokens | Prefill (`tok/s`) | TTFT / Wall | Status |
|---|---:|---:|---:|---|
| `4K` | `4,116` | `6,499` | `0.63 s` | PASS |
| `8K` | `8,210` | `8,044` | `1.02 s` | PASS |
| `16K` | `16,405` | `11,408` | `1.44 s` | PASS |
| `32K` | `32,786` | `12,258` | `2.67 s` | PASS |
| `64K` | `65,555` | **`12,444`** | `5.27 s` | PASS |
| `128K` | `131,091` | `11,455` | `11.44 s` | PASS |
| `256K` | `262,163` | **`12,028`** | `21.80 s` | PASS |
| `1M` Needle (`CONTEXT=1048576`, `50%` depth) | `1,048,454` | **`~10,983`** | **`95.46 s`** | PASS |

### Concurrent decode (`sparkDash`, `T=1.0`, `thinking=false`, `max_tokens=400`, aggregate `tok/s`)

| Workload | `C1` | `C2` | `C4` | `C8` | `C16` |
|---|---:|---:|---:|---:|---:|
| **Prose** | `243.8` | `344.9` | `460.8` | `557.4` | **`662.3`** |
| **JSON** | **`417.7`** | **`582.0`** | **`590.5`** | **`630.8`** | **`695.5`** |

### Drafter head A/B: `INT8` (`DRAFT_1AG=1`) vs `BF16` (`DRAFT_1AG=0`)

[Measured] Identical binary, identical `ROWS_CAP`, fresh `TF_DSV41_CALIB=zig` calibration on both arms, fixed-seed `max_tokens=400`:

| Check | `BF16` head (`DRAFT_1AG=0`) | `INT8` head (`DRAFT_1AG=1`) | Gain |
|---|---:|---:|---:|
| Draft pass latency (`calib-zig`) | `2.324 ms` | **`1.817 ms`** | **`-21.8%`** |
| Seeded `T=0.7` `C1` (Prose / Code / Struct) | `157.7 / 272.3 / 324.5` | **`177.5 / 312.4 / 366.4 tok/s`** | **`+12.6% / +14.7% / +12.9%`** |
| Seeded `T=1.0` `C1` (Prose / Code / Struct) | `148.6 / 222.9 / 311.3` | **`173.6 / 261.9 / 355.2 tok/s`** | **`+16.8% / +17.5% / +14.1%`** |
| Seeded `T=1.0` `C4` (aggregate) | `372.0` | **`403.9 tok/s`** | **`+8.6%`** |
| Seeded `T=1.0` `C16` (plain aggregate) | `625.3` | `625.0 tok/s` | Tied (plain) |

### Concurrent exactness & container checks (`ROWS_CAP=16`, `DRAFT_1AG=1`)

[Measured] Verified on the shipped configuration (`0` ECC, `56.9 GiB/GPU` at `512K` default / `58.4 GiB/GPU` at `1M`, `0%` post-load idle at `42–60 W`):
- **Prompt length sweep (`pt=15..36`):** `22/22` PASS.
- **Per-token logprobs across `B=1,2,3,4,8,16` (`pt=19, 70, 320`, `T=0`):** **`18/18` exact (`max_dlp = 0.000000`)**.
- **`96`-token repeats & cross-batch parity (`B=1,2,4,8,16`, `T=0`):** `34/34` repeats exact, `28/28` identical to solo.
- **Seeded stochastic parity (`T=0.7` & `T=1.0`, `B=1` & `B=4`):** exact solo repeat and `B=4 == B=1`.
- **Container checks (`fitq-dsv41:v2`):** `tools/smoke.py --basic` PASS, strict `xgrammar` JSON schema PASS (`libtfgrammar.so`), `tools/needle.py --tokens 1048576` PASS (`1,048,454` tokens in `95.46 s`).

## Reference base profile (plain decode, `4K / 64K / 1M`)

[Calculated] Earlier full-width plain-decode reference measurements (aggregate prose `tok/s` with `1M` shared prefix) for comparison against [ROOFLINE.md](ROOFLINE.md):

| Users | `4K` full / replay / wall | `64K` full / replay / wall | `1M` full / replay / wall |
|---:|---:|---:|---:|
| `2` | `221.75 / 221.02 / 194.74` | `213.63 / 212.86 / 181.97` | `216.95 / 219.63 / 87.96` |
| `4` | `374.37 / 370.48 / 304.88` | `359.96 / 357.30 / 286.47` | `359.22 / 375.65 / 168.15` |
| `8` | `589.94 / 587.39 / 430.15` | `567.26 / 565.22 / 411.44` | `562.34 / 594.26 / 230.01` |
| `16` | `855.19 / 853.78 / 560.51` | `811.53 / 809.95 / 537.85` | `820.84 / 856.92 / 295.68` |

## Repeating the measurements

Use `tools/bench.py` for a local HTTP comparison with identical prompt lengths and generation limits, or [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (`temperature=1.0`, `thinking=false`, `max_tokens=400`, `prose`/`json`). Run benchmarks on an otherwise idle server.

[Configuration](../../README.md#configuration) · [Roofline assumptions](ROOFLINE.md)
