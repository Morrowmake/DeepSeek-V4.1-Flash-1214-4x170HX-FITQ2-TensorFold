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

The `138.76 GiB` of Engram tables are memory-mapped from the checkpoint. With less RAM than that, cold rows are read from the NVMe while decoding. `patches/recipe-only/0006-engram-read-ahead.patch` queues those reads ahead (`MADV_WILLNEED` on the rows of the coming windows, including the draft-end warm when the Engram gate is off) and keeps a packed-row cache, so the device serves them at queue depth instead of one page fault at a time. `TF_DSV41_ENGRAM_ADVISE=0` turns the read-ahead off.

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

Up to `32K` the packed-row cache serves most prompt rows and the `madvise` calls cost about 10%; beyond that the read-ahead wins by 16–25%. The unpatched rows are the recipe without this patch on the same host (`40 GiB` container limit); its prose decode was `130.9 / 184.2 / 255.5 / 325.0 / 451.5`. Beyond `32K` prefill is still below the reference rig (it reached about `85k` reads/s of the device's `188k`, so the prompt-scan reads are not yet deep enough).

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
