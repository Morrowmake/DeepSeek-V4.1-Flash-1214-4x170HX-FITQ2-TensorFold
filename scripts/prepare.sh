#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"
validate_config
exec 8>"$STATE/prepare.lock"
flock -n 8 || die 'Preparation already in progress.'
[[ ! -s $STATE/ranks ]] || die 'Stop the current server before preparing.'
check_patches

prebuilt=0
if [[ -n $PREBUILT_DIR && -x $PREBUILT_DIR/bin/tensorfold-dsv41 && -x $PREBUILT_DIR/bin/tf-dsv41 &&
      -x $PREBUILT_DIR/bin/tf-dsv41-assets && -x $PREBUILT_DIR/bin/tf-dsv41-token-map &&
      -s $PREBUILT_DIR/share/tp_mailbox.fatbin && -s $PREBUILT_DIR/share/patches.sha256 &&
      $(<"$PREBUILT_DIR/share/patches.sha256") == "$(patch_hash)" ]]; then
  prebuilt=1
fi

if ((prebuilt == 1)); then
  for tool in fitq python3; do command -v "$tool" >/dev/null || die "Missing $tool"; done
else
  for tool in git zig nvcc fitq python3; do command -v "$tool" >/dev/null || die "Missing $tool"; done
  [[ $(zig version) == 0.17.0 ]] || die 'Install Zig 0.17.0.'
  nvcc --version | grep -F 'release 13.3,' >/dev/null || die 'Use CUDA Toolkit 13.3.'
fi

shards=("$MODEL_DIR"/*.safetensors)
[[ ${#shards[@]} == 49 && -s $MODEL_DIR/fitq_manifest.json ]] || die 'Expected 49 shards and fitq_manifest.json.'
before=$(signature)
model_sig=$(model_signature)

if [[ ${1:-} != --force && -s $STATE/verified && $(<"$STATE/verified") == "$model_sig" ]]; then
  echo '[1/3] Checkpoint shards already verified (skipping fitq verify; pass --force to re-verify).'
else
  echo '[1/3] Verifying 49 FITQ checkpoint shards (one-time per checkpoint)...'
  fitq verify "$MODEL_DIR"
  [[ $model_sig == "$(model_signature)" ]] || die 'Checkpoint files changed during verification.'
  printf '%s\n' "$model_sig" > "$STATE/verified"
fi

work=$(mktemp -d "$STATE/prepare.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/assets"

if ((prebuilt == 1)); then
  echo '[2/3] Using prebuilt TensorFold binaries from container image (skipping compile).'
  asset_bin=$PREBUILT_DIR/bin
else
  echo '[2/3] Cloning, patching and compiling TensorFold for sm_80 (one-time, ~15-20 min)...'
  git clone --filter=blob:none --no-checkout https://github.com/ashhart/TensorFold.git "$work/src"
  git -C "$work/src" checkout --detach "$BASE"
  [[ $(git -C "$work/src" rev-parse HEAD) == "$BASE" ]]
  for tier in upstream recipe-only; do
    git -C "$work/src" -c user.name=Morrowmake -c user.email=noreply@morrowmake.org \
      am "$ROOT/patches/$tier/"*.patch
  done
  git -C "$work/src" diff --check "$BASE" HEAD
  mkdir "$work/install"
  (
    cd "$work/src"
    nvcc -std=c++17 -O3 -arch=sm_80 -fatbin zig/src/fabric/tp/mailbox.cu -o "$work/install/tp_mailbox.fatbin"
    zig build dsv41-assets -Doptimize=ReleaseFast -p "$work/install"
    zig build dsv41-serve -Doptimize=ReleaseFast -Dsm=80 -Dnvcc="$(command -v nvcc)" \
      -Ddsv41-nvcc="$(command -v nvcc)" -Dtp-fatbin="$work/install/tp_mailbox.fatbin" -p "$work/install" --summary all
  )
  for exe in tensorfold-dsv41 tf-dsv41 tf-dsv41-assets tf-dsv41-token-map; do test -x "$work/install/bin/$exe"; done
  asset_bin=$work/install/bin
fi

echo '[3/3] Generating RoPE table and Engram token map...'
"$asset_bin/tf-dsv41-assets" rope-bin "$MODEL_DIR" "$work/assets/rope.bin" --rows "$ROPE_ROWS"
"$asset_bin/tf-dsv41-token-map" --tokenizer "$MODEL_DIR/tokenizer.json" \
  --config "$MODEL_DIR/config.json" --output "$work/assets/engram-token-map.bin"
python3 - "$work/assets" "$ROPE_ROWS" <<'PY'
import pathlib, struct, sys
assets = pathlib.Path(sys.argv[1])
rope = assets / "rope.bin"
with rope.open("rb") as f:
    magic, rows, dim = struct.unpack("<8sII", f.read(16))
if magic != b"DSV41RP1" or rows < int(sys.argv[2]) or dim != 64 or rope.stat().st_size != 16 + rows * dim * 8:
    raise SystemExit("Invalid RoPE table")
with (assets / "engram-token-map.bin").open("rb") as f:
    if f.read(8) != b"DSENGR01":
        raise SystemExit("Invalid Engram token map")
PY

[[ $before == "$(signature)" ]] || die 'Inputs changed during preparation.'
rm -f "$STATE/ready"
if ((prebuilt == 0)); then
  if [[ -e $STATE/install ]]; then mv "$STATE/install" "$work/old-install"; fi
  mv "$work/install" "$STATE/"
fi
if [[ -e $STATE/assets ]]; then mv "$STATE/assets" "$work/old-assets"; fi
mv "$work/assets" "$STATE/"
printf '%s\n' "$before" > "$STATE/ready"
echo 'Checkpoint verified and TensorFold prepared.'
