# DeepSeek-V4.1-Flash-1214 on four CMP 170HX GPUs

Run [the FITQ 2.60 bpw checkpoint](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) with [TensorFold](https://github.com/ashhart/TensorFold) on a single Linux host. The launcher starts four tensor-parallel ranks and exposes an OpenAI-compatible chat endpoint. It verifies the checkpoint and builds the pinned engine on first use.

[Quick start](#quick-start) · [Configuration](#configuration) · [Results](docs/speed/RESULTS.md) · [Hardware limits](docs/speed/ROOFLINE.md) · [Docker](docker/README.md)

## Before you start

- Use four 64 GiB CMP 170HX cards with working direct peer access **between every pair**. Check both directions with a CUDA peer-copy correctness test. A topology listing alone cannot establish that the copies preserve data.
- Use a 64-bit Linux host, Bash, Git, GNU coreutils, util-linux, Python 3.10+, Zig **0.17.0**, CUDA Toolkit **13.3**, a compatible NVIDIA driver and NCCL. Make `nvcc` and `zig` available on `PATH` and `libnccl.so.2` discoverable by the loader.
- [Measured] The [checkpoint](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) occupies **314.48 GiB** across **49 safetensors shards** and metadata. GPU weights total **175.67 GiB**, including the **6.74 GiB fq4** DSpark drafter. The **138.76 GiB** packed fq6 Engram tables stay in host memory. Allow extra storage for the build and assets.
- [Estimated] Plan for at least 256 GiB of host RAM, preferably more for filesystem cache. Hosts with less RAM still work: the Engram tables are read from the checkpoint on demand (see [Hosts with less RAM than the Engram tables](#hosts-with-less-ram-than-the-engram-tables)). Allow 192 MiB or more of free shared memory, a common PID namespace and access to sibling process file descriptors through procfs.

## Quick start

Run from the recipe directory. Skip the download if the complete checkpoint is already present.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'git+https://github.com/Morrowmake/fitq.git@v2.0.4' tokenizers
export MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
hf download Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw --local-dir "$MODEL_DIR"
cp scripts/local.sh.example scripts/local.sh
chmod 600 scripts/local.sh
./start.sh
```

Set any persistent overrides in `scripts/local.sh`. The template respects environment overrides. `./start.sh prepare` performs verification, patching, compilation and asset generation without starting a server. Run it again to force full verification. Subsequent starts check the patch hashes, model metadata and shard file statistics.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Why is the sky blue?"}],"max_tokens":128}'
```

The default endpoint binds to loopback. Set `API_KEY` before changing `HOST` to a public interface. For an authenticated request include `-H "Authorization: Bearer $API_KEY"`. Use a TLS proxy for remote clients. Rank logs and generated files live under `.runtime/`.

## Measured performance (`4× CMP 170HX`, `180 W`)

[Measured] Default launch configuration (`CONTEXT=524288`, `ROWS_CAP=16`, `TF_DSV41_GRAPHS_MAX=128`, `CONCURRENT_DRAFT=1`, `DRAFT_1AG=1`, `WKV_COMPACT=1`, `GUMBEL_DIRECT=1`, persistent `TF_DSV41_CALIB=zig`) benchmarked with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (`temperature=1.0`, `thinking=false`, `max_tokens=400`, `56.9 GiB/GPU`, `0` ECC, `0%` post-load idle):

### Cold prefill (`0` cached tokens)

| Context | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` | `1M` Needle (`CONTEXT=1048576`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill (`tok/s`)** | `6,499` | `8,044` | `11,408` | `12,258` | **`12,444`** | `11,455` | **`12,028`** | **`~10,983`** (`PASS`) |
| **TTFT / Wall** | `0.63 s` | `1.02 s` | `1.44 s` | `2.67 s` | `5.27 s` | `11.44 s` | `21.80 s` | **`95.46 s`** (`50%` depth) |

### Concurrent decode (`sparkDash`, `T=1.0`, aggregate `tok/s`)

| Workload | `C1` | `C2` | `C4` | `C8` | `C16` |
|---|---:|---:|---:|---:|---:|
| **Prose** | `243.8` | `344.9` | `460.8` | `557.4` | **`662.3`** |
| **JSON** | **`417.7`** | **`582.0`** | **`590.5`** | **`630.8`** | **`695.5`** |

[Measured] **Exactness & runtime checks:** `18/18` `0.000000` per-token logprob diff across `B=1,2,3,4,8,16` (vs solo), `22/22` short-prompt sweep (`pt=15..36`), `34/34` `96`-token repeats, `28/28` vs solo, exact seeded `T=0.7` & `T=1.0` (`B=1` & `B=4`), strict `xgrammar` JSON schema PASS, and `1M` needle PASS (`56.9 GiB/GPU` at `512K` default / `58.4 GiB/GPU` at `1M`, `0%` idle at `42–60 W`). See [docs/speed/RESULTS.md](docs/speed/RESULTS.md) for the full A/B breakdown.


### Hosts with less RAM than the Engram tables

The `138.76 GiB` of Engram tables are memory-mapped from the checkpoint. With less RAM than that, cold rows are read from the NVMe while decoding. `patches/recipe-only/0006-engram-read-ahead.patch` queues those reads ahead (`MADV_WILLNEED` on the rows of the coming windows, including the draft-end warm when the Engram gate is off; prompt scans over 4,096 rows keep 8 rows queued ahead of each decoding lane instead of queueing the whole prompt at once) and keeps a packed-row cache, so the device serves them at queue depth instead of one page fault at a time. `TF_DSV41_ENGRAM_ADVISE=0` turns the read-ahead off.

[Measured] `4×` A100 80GB PCIe, **62 GB host RAM** (container limit `48 GiB`), Engram on a PCIe Gen3 DRAM-less NVMe (`8.3k` random 4K reads/s at QD1, `188k` at QD32). Same binary and host, `TF_DSV41_ENGRAM_ADVISE=1` vs `0`; `sparkDash` `T=1.0`, `thinking=false`, `max_tokens=400`; median of 6 runs:

| Prose decode (aggregate `tok/s`) | `C1` | `C2` | `C4` | `C8` | `C16` | Major page faults / run |
|---|---:|---:|---:|---:|---:|---:|
| Read-ahead on (default) | **`234.4`** | **`352.9`** | **`511.3`** | **`649.5`** | **`707.5`** | `~0.2k` |
| Read-ahead off | `144.6` | `201.0` | `290.2` | `377.1` | `482.6` | `~321k` |

| Cold prefill (`tok/s`) | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Read-ahead on (default) | `12,307` | `13,823` | `16,001` | `17,514` | **`7,755`** | **`6,844`** | **`6,783`** |
| Read-ahead off | `14,118` | `13,381` | `18,968` | `19,724` | `6,225` | `5,778` | `5,962` |
| Unpatched recipe | `11,953` | `14,045` | `7,304` | `2,905` | `2,874` | `2,881` | `2,072` |

| TTFT (cold prefill) | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Read-ahead on (default) | `0.41 s` | `0.67 s` | `1.10 s` | `1.95 s` | `8.53 s` | `19.23 s` | `38.72 s` |
| Read-ahead off | `0.40 s` | `0.72 s` | `0.98 s` | `1.77 s` | `10.64 s` | `22.80 s` | `44.08 s` |
| Unpatched recipe | `0.48 s` | `0.72 s` | `2.39 s` | `11.43 s` | `22.95 s` | `45.64 s` | `126.67 s` |

Up to `32K` the packed-row cache serves most prompt rows and the `madvise` calls cost about 10%; beyond that the read-ahead wins by 16–25%. The unpatched rows are the recipe without this patch on the same host (`40 GiB` container limit); its prose decode was `130.9 / 184.2 / 255.5 / 325.0 / 451.5`. These cold runs were measured before the prompt-scan read-ahead was bounded (about `85k` reads/s of the device's `188k`); the bounded runs below reach `127–136k` reads/s.

[Measured] Bounded prompt-scan read-ahead, same host, quiet (no other load), page cache warm from earlier runs (sparkDash reuses its prompts), 2 runs each. "Whole-window" is the earlier revision of this patch, which queued every row of a prompt at once:

| Prefill `tok/s` (TTFT) | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bounded, run 1 | `11,219` (`0.45 s`) | `13,593` (`0.68 s`) | `18,900` (`0.94 s`) | `19,778` (`1.74 s`) | `13,250` (`5.03 s`) | `14,174` (`9.33 s`) | `14,726` (`17.88 s`) |
| Bounded, run 2 | `11,167` (`0.45 s`) | `13,231` (`0.70 s`) | `18,443` (`0.96 s`) | `19,766` (`1.73 s`) | `14,024` (`4.75 s`) | `14,450` (`9.15 s`) | `14,995` (`17.56 s`) |
| Whole-window, run 1 | `13,405` (`0.39 s`) | `13,366` (`0.69 s`) | `18,493` (`0.96 s`) | `19,069` (`1.80 s`) | `14,075` (`4.73 s`) | `14,517` (`9.11 s`) | `15,095` (`17.44 s`) |
| Whole-window, run 2 | `11,261` (`0.44 s`) | `13,209` (`0.69 s`) | `18,301` (`0.97 s`) | `19,176` (`1.79 s`) | `14,198` (`4.69 s`) | `13,673` (`9.66 s`) | `7,557` (`34.77 s`) |

| Decode (`C1` median, `C2+` aggregate `tok/s`) | `C1` | `C2` | `C4` | `C8` | `C16` |
|---|---:|---:|---:|---:|---:|
| Bounded r1, prose | `203.6` | `339.8` | `496.9` | `626.8` | `697.1` |
| Bounded r1, code | `212.0` | `341.0` | `485.4` | `646.7` | `735.3` |
| Bounded r1, JSON | `422.5` | `584.4` | `686.6` | `737.7` | `829.3` |
| Bounded r2, prose | `230.2` | `331.6` | `482.4` | `621.1` | `705.8` |
| Bounded r2, code | `227.1` | `332.1` | `482.9` | `620.0` | `694.3` |
| Bounded r2, JSON | `414.6` | `633.6` | `683.5` | `746.8` | `817.1` |
| Whole-window r1, prose | `216.5` | `305.6` | `479.5` | `598.0` | `662.0` |
| Whole-window r1, code | `243.0` | `373.5` | `514.3` | `639.6` | `749.6` |
| Whole-window r1, JSON | `401.4` | `600.2` | `693.1` | `751.7` | `766.4` |
| Whole-window r2, prose | `199.7` | `261.3` | `370.9` | `520.8` | `602.2` |
| Whole-window r2, code | `188.8` | `314.2` | `437.0` | `594.0` | `695.8` |
| Whole-window r2, JSON | `354.0` | `552.5` | `647.4` | `743.8` | `800.9` |

On a quiet host the two are within run-to-run noise. The bounding matters under concurrent load: with the whole-window version, a `256K` prompt during real traffic queued over 2,000 reads on the device and ran at `1,867 tok/s` (`141 s` TTFT), because the rows the lanes needed next waited behind reads for the end of the prompt. Bounded, the device holds about 110–170 reads in flight and served `127–136k` reads/s during `64K`–`128K` prefill.

## Configuration

| Setting | Default | Effect |
|---|---|---|
| `MODEL_DIR` | Download directory above | Absolute path containing the manifest, tokenizer, config and shards |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | HTTP listener. The ranks use loopback port 29500 for coordination. |
| `API_KEY` | Empty | Bearer key for chat requests |
| `CONTEXT` | `524288` | Per-request context window (`512K` default; supports up to `1048576` / `1M`) |
| `DRAFT_DEPTH` | `7` | Solo proposal limit. Supported values are 5, 6 and 7. |
| `CONCURRENT_DRAFT` | `1` | Adaptive speculative drafting across 1–16 streams from measured host timings (`TF_DSV41_CALIB=zig`) |
| `DRAFT_1AG` | `1` | Keyed `INT8` shortlist drafter head across `T >= 0` (`-21.8%` draft pass time vs `BF16`; set `0` for `BF16` device chain) |
| `ROWS_CAP` | `16` | Forward verification row cap (`16` keeps all `C1–C16` batches inside the single-pass bit-exact path) |
| `GUMBEL_DIRECT` | `1` | Direct on-GPU full-vocabulary Gumbel-Max sampling for `T=1.0, top_p=1.0` (auto-falls back on non-finite rows) |
| `EDIT_LEARNER` | `1` | Try prompt and edit matches before neural proposals |
| `WKV_COMPACT` | `1` | Reuse complete histories during prefill |
| `MAX_TOKENS` | `262144` | Default per-request completion cap |
| `SESSION_RAM_MIB` | `8192` | Host session KV cache budget per rank (`32 GiB` total across 4 ranks) |

The profile uses devices `0,1,2,3` in PCI bus order, a `524,288`-token (`512K`) default per-request context limit (configurable up to `1,048,576` via `CONTEXT`), 16 slots and **3,145,728 pooled KV tokens**. The pool is shared across slots. Independent long prompts compete for that capacity.

Complete 16,384-token replay chunks use replicated attention. Decode always uses the local shard. Packed Engram exchange uses host shared memory during decode. The transport uses a direct mailbox with lossless BF16 compression. First startup measures host verify/draft latencies once (`TF_DSV41_CALIB=zig`, ~3.5 s) and caches them under `.runtime/calib/` for subsequent restarts.

**Concurrent exactness:** Single-pass 1–16-row ordered reductions preserve solo execution across `B=1..16` (`ROWS_CAP=16` default), delivering `0.000000` logprob parity across batch sizes with `CONCURRENT_DRAFT=1` and `DRAFT_1AG=1` enabled. See [docs/speed/RESULTS.md](docs/speed/RESULTS.md) for the complete verification matrix.

```bash
./start.sh restart
WKV_COMPACT=0 EDIT_LEARNER=0 ./start.sh restart
./stop.sh
```

## Verify a running server

In a new shell, activate the Python environment first. Source the configuration in a subshell to pass the endpoint, model directory and key to the tools.

```bash
(
  source scripts/config.sh
  python3 tools/smoke.py
  python3 tools/needle.py --tokens 16384 --depth 0.5
  python3 tools/needle.py --tokens 500000 --depth 0.8   # or start with CONTEXT=1048576 for --tokens 1048576
  python3 tools/bench.py --users 1 2 4 8 16 --tokens 256
)
```

The full smoke test also checks reasoning and tool-call arguments without executing any tool. The needle test reserves space for the chat template and answer and checks actual server token counts. The benchmark reports client-observed rates, including scheduling and network time. Run it on an otherwise idle server.

## Build and attribution

[Upstream series](patches/upstream/README.md) · [Recipe-only series](patches/recipe-only/README.md) · [Changelog](CHANGELOG.md) · [Full credits and licenses](CREDITS.md)

### Credits

- **[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — base model.
- **[ashhart / TensorFold](https://github.com/ashhart/TensorFold)** — inference engine and server (Apache 2.0).
- **[knapcio / ds41-fast](https://github.com/knapcio/ds41-fast)** — inspired the one-AllGather shortlist rollout, INT8 Markov drafter head, host shared-memory Engram exchange, and prefill compact WKV ideas adapted in this recipe.
- **[MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** — inspired the serving recipe structure and workflow, and created **[sparkDash](https://github.com/MiaAI-Lab/sparkDash)** used for the benchmark measurements above.
- **[XGrammar](https://github.com/mlc-ai/xgrammar)** (`v0.2.8`, Apache 2.0) — structured JSON and grammar-constrained decoding (`libtfgrammar.so`) bundled in the Docker image.
- **[Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)** (Apache 2.0) — tokenizer support for asset generation and verification tools.

If startup fails, inspect `.runtime/logs/rank-0.log` and the three follower logs. Check GPU peer access, free memory, listening ports and the checkpoint directory. `./stop.sh` only signals recorded rank processes whose executable and start time still match.
