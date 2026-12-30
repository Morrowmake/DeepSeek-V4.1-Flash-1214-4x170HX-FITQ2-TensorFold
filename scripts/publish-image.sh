#!/usr/bin/env bash
# Push the locally built TensorFold serving image to a container registry (for example GHCR).
# Run explicitly only when you intend to publish a prebuilt image.
# Requires GHCR_IMAGE (e.g. ghcr.io/morrowmake/dsv41-fitq2-4x170hx) and GHCR_TOKEN / GITHUB_TOKEN / gh auth.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source scripts/config.sh

IMAGE="${IMAGE:-fitq-dsv41}"
GHCR_IMAGE="${GHCR_IMAGE:?Set GHCR_IMAGE (e.g. ghcr.io/owner/dsv41-fitq2-4x170hx)}"
REPO_URL="${REPO_URL:-https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold}"

docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Image $IMAGE not found. Build it first with: docker build -f docker/Dockerfile -t $IMAGE ."
hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
expected=$(patch_hash)
[[ -n "$hash" && "$hash" == "$expected" ]] || die "Image $IMAGE label tf.patches ($hash) does not match current patches ($expected). Rebuild first."

tag="sm80-${hash:0:12}"
token="${GHCR_TOKEN:-${GITHUB_TOKEN:-$(gh auth token 2>/dev/null || true)}}"
[[ -n "$token" ]] || die "Set GHCR_TOKEN or run: gh auth login -s write:packages"
user="${GHCR_USER:-$(gh api user --jq .login 2>/dev/null || echo "${GHCR_IMAGE#ghcr.io/}" | cut -d/ -f1)}"

docker tag "$IMAGE" "$GHCR_IMAGE:$tag"
docker tag "$IMAGE" "$GHCR_IMAGE:latest"

login_dir=$(mktemp -d)
trap 'rm -rf -- "$login_dir"' EXIT
printf '%s\n' "$token" | DOCKER_CONFIG="$login_dir" docker login ghcr.io -u "$user" --password-stdin >/dev/null
DOCKER_CONFIG="$login_dir" docker push "$GHCR_IMAGE:$tag"
DOCKER_CONFIG="$login_dir" docker push "$GHCR_IMAGE:latest"
echo "Published $GHCR_IMAGE:$tag and $GHCR_IMAGE:latest"
