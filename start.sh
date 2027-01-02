#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
source scripts/ranks.sh
case ${1:-start} in
  stop) exec ./stop.sh ;;
  prepare) shift; exec ./scripts/prepare.sh "$@" ;;
  start|restart|foreground) ;;
  *) die 'Usage: ./start.sh [start|restart|stop|prepare|foreground]' ;;
esac
validate_config
exec 9>"$STATE/server.lock"
flock -n 9 || die 'Launcher busy.'
if [[ ${1:-} == restart ]]; then stop_ranks; fi
[[ ! -s $STATE/ranks ]] || die 'Rank records already exist. Use ./start.sh restart.'
check_patches
wanted=$(signature)
if [[ ! -s $STATE/ready || $(<"$STATE/ready") != "$wanted" || ! -x $BIN/tensorfold-dsv41 ||
      ! -x $BIN/tf-dsv41 || ! -s $TF_TP_KERNEL_IMAGE || ! -s $TF_DSV41_ASSETS/rope.bin ||
      ! -s $TF_DSV41_ASSETS/engram-token-map.bin ]]; then
  ./scripts/prepare.sh
fi
exec 8>"$STATE/prepare.lock"
flock -n 8 || die 'Preparation already in progress.'
[[ $(<"$STATE/ready") == "$wanted" ]] || die 'Prepared files changed during setup.'
mkdir -p "$STATE/logs"
: > "$STATE/ranks"
trap stop_ranks EXIT
trap 'exit 130' INT TERM
launch() {
  local rank=$1 exe=$2 pid tick attempt
  shift 2
  TF_TP_RANK=$rank TF_TP_DEVICE=$rank nohup "$BIN/$exe" "$@" \
    </dev/null >"$STATE/logs/rank-$rank.log" 2>&1 8>&- 9>&- &
  pid=$!
  tick=$(awk '{print $22}' "/proc/$pid/stat")
  printf '%s %s %s\n' "$pid" "$tick" "$exe" >> "$STATE/ranks"
  for ((attempt=0; attempt<100; attempt++)); do
    if rank_alive "$pid" "$tick" "$exe"; then return 0; fi
    sleep 0.05
  done
  die "Rank $rank did not start. See $STATE/logs/rank-$rank.log"
}
serve_args=(serve "$MODEL_DIR" --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
  --context "$CONTEXT" --max-tokens "$MAX_TOKENS" --top-p "$TOP_P" --no-thinking)
if [[ ${TOP_K:-0} != 0 ]]; then serve_args+=(--top-k "$TOP_K"); fi
if [[ ${VISION:-0} == 1 ]]; then serve_args+=(--vision); fi
launch 0 tensorfold-dsv41 "${serve_args[@]}"
for ((rank=1; rank<TP; rank++)); do launch "$rank" tf-dsv41 follow "$MODEL_DIR" "$TF_DSV41_ASSETS"; done
deadline=$((SECONDS + 3600))
while :; do
  check_ranks || die "A rank exited during startup. See $STATE/logs."
  if python3 tools/smoke.py --health-only 2>/dev/null; then break; fi
  ((SECONDS < deadline)) || die "Health check timed out. See $STATE/logs."
  sleep 2
done
python3 tools/smoke.py --basic
check_ranks || die 'A rank exited during smoke testing.'
./scripts/banner.sh
if [[ ${1:-} == foreground ]]; then
  wait -n
  exit 1
fi
trap - EXIT INT TERM
