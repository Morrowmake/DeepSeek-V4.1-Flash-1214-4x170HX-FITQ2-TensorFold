# TensorFold integration

Base [ashhart/TensorFold at ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7](https://github.com/ashhart/TensorFold/commit/ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7). These patches are local integration candidates. Apply them together in filename order.

1. FITQ manifest reader, packing validation and host row oracle.
2. CUDA execution plans, dense and expert kernels, and host and device contracts.
3. Direct four-rank mailbox transport with lossless BF16Z transfers through 24 decode rows.
4. DeepSeek V4.1 runtime, SM80 prefill and decode, resident attention, packed Engram, verified solo DSpark widths 5–7, edit proposals and the batch-invariant decode fixes.
5. Single-pass 1–16-row bit-exact FITQ expert, shared-expert, pair, plain8, and attention reductions (matching solo execution across concurrent batches) and removal of the broken 17–24-row prefill window.
6. Native CUDA DeepSeek-V4.1 vision tower (32-layer ViT + 3×3 aligner, supporting both BF16/FP8 and FITQ 2.0 `fq6`/`plain8`/`exact` vision weights), rank-0 `--vision` multimodal serving, per-slot image prefix-cache guards, and TP=1..4 `TF_DSV41_VISION` agreement.

For strict decode, set `TF_DSV41_BATCH_INVARIANT=1` and disable `TF_DSV41_REPL_ATTN`, `TF_DSV41_INDEX_PAGES` and `TF_DSV41_ENGRAM_COMPACT_WKV`. The router counts rows in the current tile. SM80 uses a fixed attention split and the expert path limits each segment to three members. See [validation scope](../../docs/speed/RESULTS.md) for the available end-to-end evidence.

From the recipe root, with a fresh destination directory, run

```bash
sha256sum -c patches/SHA256SUMS
git clone https://github.com/ashhart/TensorFold.git TensorFold
git -C TensorFold checkout --detach ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7
git -C TensorFold am "$PWD"/patches/upstream/*.patch
git -C TensorFold diff --check ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7 HEAD
```

The standalone tier has no concurrent proposal settings. Use the [second series](../recipe-only/README.md) before running the supplied launcher.
