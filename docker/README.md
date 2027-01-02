# Run in Docker

Use a Linux x86-64 host with NVIDIA Container Toolkit, working peer access across the four GPUs, and the checkpoint already downloaded. The multi-stage `docker/Dockerfile` builds TensorFold (`sm_80`), the direct mailbox fatbin, `libtfgrammar.so` (`xgrammar v0.2.8`), and the pinned vision decoders (`libjpeg-turbo 3.1.4.1`, `libwebp 1.6.0`) at **image-build time**, producing a lean `cuda:13.3.1-runtime` image (~5.7 GB) with no Zig toolchain or build cache inside. First startup verifies the mounted checkpoint, generates the RoPE and Engram map files, and loads weights straight onto the GPUs without compiling. The named volume retains the verification receipt and generated assets. The checkpoint mount is read-only.

Set `MODEL_DIR` and `API_KEY` in the calling shell. The container listens on all its interfaces and requires a key. Publish only to loopback for local use.

### Pull the prebuilt image (fastest)

```bash
docker run --rm --init --name fitq-dsv41 \
  --gpus '"device=0,1,2,3"' --shm-size=1g --ulimit memlock=-1 \
  -v "$MODEL_DIR:/model:ro" -v fitq-serve:/opt/recipe/.runtime \
  -p 127.0.0.1:8000:8000 -e API_KEY \
  ghcr.io/morrowmake/dsv41-fitq2-4x170hx:latest
```

### Or build locally from source

```bash
PHASH=$(sha256sum patches/SHA256SUMS | awk '{print $1}')
docker build -f docker/Dockerfile --label "tf.patches=$PHASH" -t fitq-dsv41 .

docker run --rm --init --name fitq-dsv41 \
  --gpus '"device=0,1,2,3"' --shm-size=1g --ulimit memlock=-1 \
  -v "$MODEL_DIR:/model:ro" -v fitq-serve:/opt/recipe/.runtime \
  -p 127.0.0.1:8000:8000 -e API_KEY fitq-dsv41
```

Pass overrides such as `-e VISION=1`, `-e EDIT_LEARNER=0`, or `-e CONCURRENT_DRAFT=1` before the image name. Stop with `docker stop --time 100 fitq-dsv41`. A forced container shutdown can leave stale rank records in the volume. After confirming that no other container uses the volume, run the same command with `stop` appended to the image name to clear inactive records.

To push a locally built image to a container registry (for example GHCR) so other machines can pull it without building from source, run `GHCR_IMAGE=ghcr.io/<owner>/<name> ./scripts/publish-image.sh`.

All ranks run in one PID namespace. A host policy that prevents sibling access to procfs file descriptors will prevent shared Engram initialization. Use the [native instructions](../README.md) if those permissions are unavailable.
