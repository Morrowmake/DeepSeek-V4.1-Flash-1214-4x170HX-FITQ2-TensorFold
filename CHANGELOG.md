# Changelog

## 2027-01-01

- Add Engram read-ahead for hosts that cannot keep the `138.76 GiB` tables resident (`patches/recipe-only/0006-engram-read-ahead.patch`): `MADV_WILLNEED` on a window's uncached rows (bounded per lane for prompt scans over 4,096 rows), the source's `issue` read-ahead hook, the draft-end warm without the Engram gate, and a packed-row cache. On a 62 GB host, prose decode `C1` `144.6 -> 234.4 tok/s` and major page faults per run `~321k -> ~0.2k`; `TF_DSV41_ENGRAM_ADVISE=0` restores the previous behaviour.

## 2026-12-31

- Default per-request context to `524,288` (`512K`, configurable up to `1,048,576` via `CONTEXT`), raise default CUDA row-graph cache cap to `128`, and cache checkpoint verification (`.runtime/verified`) separately from `CONTEXT`/recipe signatures so changing `CONTEXT` skips re-hashing unchanged shards.
- Add single-pass 1–16-row bit-exact FITQ expert, shared-expert, pair, plain8, and attention reductions (`patches/upstream/0005-exact-fitq-reductions.patch`), achieving `18/18` `0.000000` logprob parity across `B=1..16` and cutting 16-row verify time to `18.77 ms` (`-13.9%`).
- Enable adaptive concurrent drafting (`CONCURRENT_DRAFT=1`, `ROWS_CAP=16`), keyed `INT8` shortlist drafter rollouts across `T >= 0` (`DRAFT_1AG=1`, `-21.8%` draft pass latency vs `BF16`), persistent boot-time Zig cost calibration (`TF_DSV41_CALIB=zig`), direct on-GPU full-vocabulary Gumbel-Max sampling (`GUMBEL_DIRECT=1`), and bounded background `warm_turns`.
- Package multi-stage CUDA 13.3 Docker image (`docker/Dockerfile`) with prebuilt `sm_80` TensorFold binaries, `xgrammar v0.2.8` (`libtfgrammar.so`), and `fitq v2.0.4`.
- Update `README.md` and `docs/speed/RESULTS.md` with verified `sparkDash` (`T=1.0` `prose`/`json`, `4K–256K` prefill, `12,444 tok/s` peak prefill, `243.8→662.3` prose / `417.7→695.5` JSON decode), `1M` needle (`95.46 s`), and `INT8` vs `BF16` drafter head receipts.
- Pin the 49-shard FITQ 2.60 bpw checkpoint with the `fq4` DSpark drafter (`175.67 GiB` GPU weights + `138.76 GiB` host Engram, `3,145,728` pooled KV tokens).
