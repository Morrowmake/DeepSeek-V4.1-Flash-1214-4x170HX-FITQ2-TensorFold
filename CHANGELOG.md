# Changelog

## 2027-01-02

- Automatically size the shared KV pool to `2,097,152` tokens (`POOL_TOKENS`, overridable) when `VISION=1` (`3,145,728` when `VISION=0`), freeing `~1.75 GiB`/GPU so rank 0 retains full headroom for the `+0.90 GiB` vision tower, 128 CUDA row graphs, and the `5.1 GiB` transient 4K prefill workspace.
- Add native CUDA DeepSeek-V4.1 vision tower and opt-in `--vision` multimodal serving (`VISION=1`, `patches/upstream/0006-deepseek-v41-cuda-vision.patch`): 32-layer ViT + 3×3 pixel-unshuffle aligner loaded on rank 0 (`+0.90 GiB` VRAM, supporting both BF16/FP8 and FITQ 2.0 `fq6`/`plain8`/`exact` vision weights), `bias_vl` MoE router bias across all 4 ranks, multi-image prompts, and image-aware prefix caching with collision and mid-image resume guards.

## 2026-12-31

- Default per-request context to `524,288` (`512K`, configurable up to `1,048,576` via `CONTEXT`), raise default CUDA row-graph cache cap to `128`, and cache checkpoint verification (`.runtime/verified`) separately from `CONTEXT`/recipe signatures so changing `CONTEXT` skips re-hashing unchanged shards.
- Add single-pass 1–16-row bit-exact FITQ expert, shared-expert, pair, plain8, and attention reductions (`patches/upstream/0005-exact-fitq-reductions.patch`), achieving `18/18` `0.000000` logprob parity across `B=1..16` and cutting 16-row verify time to `18.77 ms` (`-13.9%`).
- Enable adaptive concurrent drafting (`CONCURRENT_DRAFT=1`, `ROWS_CAP=16`), keyed `INT8` shortlist drafter rollouts across `T >= 0` (`DRAFT_1AG=1`, `-21.8%` draft pass latency vs `BF16`), persistent boot-time Zig cost calibration (`TF_DSV41_CALIB=zig`), direct on-GPU full-vocabulary Gumbel-Max sampling (`GUMBEL_DIRECT=1`), and bounded background `warm_turns`.
- Package multi-stage CUDA 13.3 Docker image (`docker/Dockerfile`) with prebuilt `sm_80` TensorFold binaries, `xgrammar v0.2.8` (`libtfgrammar.so`), and `fitq v2.0.4`.
- Update `README.md` and `docs/speed/RESULTS.md` with verified `sparkDash` (`T=1.0` `prose`/`json`, `4K–256K` prefill, `12,444 tok/s` peak prefill, `243.8→662.3` prose / `417.7→695.5` JSON decode), `1M` needle (`95.46 s`), and `INT8` vs `BF16` drafter head receipts.
- Pin the 49-shard FITQ 2.60 bpw checkpoint with the `fq4` DSpark drafter (`175.67 GiB` GPU weights + `138.76 GiB` host Engram, `3,145,728` pooled KV tokens).
