# Credits and licenses

- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) created the original model. Read the model card and license before deployment or redistribution.
- [TensorFold](https://github.com/ashhart/TensorFold) provides the inference engine and server. Its [Apache 2.0 license](https://github.com/ashhart/TensorFold/blob/ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7/LICENSE) applies to engine sources.
- [knapcio/ds41-fast](https://github.com/knapcio/ds41-fast) inspired the one-AllGather shortlist rollout, INT8 Markov drafter head, host shared-memory Engram exchange and prefill compact WKV ideas adapted in this recipe.
- [MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) inspired the local configuration, setup and verification workflow, and provides [sparkDash](https://github.com/MiaAI-Lab/sparkDash) used for the benchmark measurements.
- [XGrammar](https://github.com/mlc-ai/xgrammar) (`v0.2.8`, Apache 2.0) provides structured JSON and grammar-constrained decoding (`libtfgrammar.so`) in the Docker image.
- [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) (`3.1.4.1`, IJG / BSD-3-Clause / zlib) and [libwebp](https://github.com/webmproject/libwebp) (`v1.6.0`, BSD-3-Clause) provide pinned JPEG and WebP decoding for `--vision` in the Docker image.
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) (`Apache 2.0`) provides tokenizer loading for asset generation and verification tools.

The recipe is distributed under the [Apache License 2.0](LICENSE). Model weights, Zig, CUDA, NCCL and other dependencies retain their own terms.
