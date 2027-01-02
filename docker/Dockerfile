# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.3.1-devel-ubuntu24.04 AS builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
ARG LIBJPEG_TURBO_TAG=3.1.4.1
ARG LIBJPEG_TURBO_COMMIT=9217719d3a58633923b096af4c1d50d304768a64
ARG LIBWEBP_TAG=v1.6.0
ARG LIBWEBP_COMMIT=4fa21912338357f89e4fd51cf2368325b59e9bd9
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7
ARG SM=80

RUN test "$(uname -m)" = x86_64 && apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates cmake curl git nasm xz-utils && \
    rm -rf /var/lib/apt/lists/* && ldconfig -p | grep -F 'libnccl.so.2' >/dev/null

RUN curl --retry 3 -fsSL -o /opt/zig.tar.xz \
    "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /opt/zig.tar.xz" | sha256sum -c - && mkdir /opt/zig && \
    tar -xJf /opt/zig.tar.xz -C /opt/zig --strip-components=1 && rm /opt/zig.tar.xz && \
    /opt/zig/zig version

RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules \
    https://github.com/mlc-ai/xgrammar /deps/xgrammar && \
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}"

RUN git clone -q --depth 1 --branch "${LIBJPEG_TURBO_TAG}" \
    https://github.com/libjpeg-turbo/libjpeg-turbo.git /deps/libjpeg-turbo && \
    test "$(git -C /deps/libjpeg-turbo rev-parse HEAD)" = "${LIBJPEG_TURBO_COMMIT}" && \
    cmake -S /deps/libjpeg-turbo -B /deps/libjpeg-turbo/build \
      -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /deps/libjpeg-turbo/build --target turbojpeg -j"$(nproc)" && \
    git clone -q --depth 1 --branch "${LIBWEBP_TAG}" \
    https://github.com/webmproject/libwebp.git /deps/libwebp && \
    test "$(git -C /deps/libwebp rev-parse HEAD)" = "${LIBWEBP_COMMIT}" && \
    cmake -S /deps/libwebp -B /deps/libwebp/build \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
      -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPDECODER=ON && \
    cmake --build /deps/libwebp/build --target webpdecoder -j"$(nproc)"

WORKDIR /tensorfold
RUN git init -q && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && \
    git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"

COPY patches/ /opt/patches/
RUN cd /opt && sha256sum --check --strict patches/SHA256SUMS && \
    cd /tensorfold && \
    for tier in upstream recipe-only; do \
      git -c user.name=Morrowmake -c user.email=noreply@morrowmake.org \
        am /opt/patches/"$tier"/*.patch; \
    done && \
    git diff --check "${TF_REF}" HEAD

RUN mkdir -p /opt/tensorfold/share /opt/tensorfold/lib && \
    nvcc -std=c++17 -O3 "-gencode=arch=compute_${SM},code=sm_${SM}" -fatbin \
      zig/src/fabric/tp/mailbox.cu -o /opt/tensorfold/share/tp_mailbox.fatbin && \
    /opt/zig/zig build dsv41-assets -Doptimize=ReleaseFast --prefix /opt/tensorfold && \
    /opt/zig/zig build dsv41-serve -Doptimize=ReleaseFast "-Dsm=${SM}" \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
      -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin \
      --prefix /opt/tensorfold --summary all && \
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast --prefix /grammar && \
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ && \
    cp -a /deps/libjpeg-turbo/build/libturbojpeg.so.0* /opt/tensorfold/lib/ && \
    cp -a /deps/libwebp/build/libwebpdecoder.so.3* /opt/tensorfold/lib/ && \
    cp -a /lib/x86_64-linux-gnu/libnccl.so.2* /opt/tensorfold/lib/ && \
    for lib in libtfgrammar.so libturbojpeg.so.0 libwebpdecoder.so.3 libnccl.so.2; do \
      test -e "/opt/tensorfold/lib/$lib"; \
    done && \
    for exe in tensorfold-dsv41 tf-dsv41 tf-dsv41-assets tf-dsv41-token-map; do \
      test -x "/opt/tensorfold/bin/$exe"; \
    done && \
    sha256sum /opt/patches/SHA256SUMS | awk '{print $1}' > /opt/tensorfold/share/patches.sha256

FROM nvidia/cuda:13.3.1-runtime-ubuntu24.04 AS runtime
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
RUN test "$(uname -m)" = x86_64 && apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates git python3-venv procps util-linux && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir \
    'git+https://github.com/Morrowmake/fitq.git@v2.0.4' tokenizers
COPY --from=builder /opt/tensorfold/ /opt/tensorfold/
ENV PATH="/opt/tensorfold/bin:/opt/venv/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/tensorfold/lib:${LD_LIBRARY_PATH:-}" \
    PREBUILT_DIR=/opt/tensorfold MODEL_DIR=/model HOST=0.0.0.0 PORT=8000
WORKDIR /opt/recipe
COPY patches/ patches/
COPY scripts/ scripts/
COPY tools/ tools/
COPY start.sh stop.sh LICENSE ./
RUN chmod +x start.sh stop.sh scripts/*.sh && sha256sum --check --strict patches/SHA256SUMS && \
    for file in start.sh stop.sh scripts/*.sh scripts/local.sh.example; do bash -n "$file"; done && \
    test "$(sha256sum patches/SHA256SUMS | awk '{print $1}')" = "$(cat /opt/tensorfold/share/patches.sha256)"
EXPOSE 8000
STOPSIGNAL SIGTERM
LABEL org.opencontainers.image.source="https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="DeepSeek-V4.1-Flash-1214 FITQ 2.60 bpw TensorFold serving image for 4x CMP 170HX (sm_80)"
ENTRYPOINT ["./start.sh"]
CMD ["foreground"]
