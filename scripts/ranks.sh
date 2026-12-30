# Linux process ownership checks. Retain the start tick so a recycled PID cannot select a different server.
rank_alive() {
  local pid=$1 tick=$2 exe=$3 current
  [[ $pid =~ ^[1-9][0-9]*$ && $tick =~ ^[0-9]+$ ]] || return 1
  [[ $exe == tensorfold-dsv41 || $exe == tf-dsv41 ]] || return 1
  # A process can disappear between any two reads during shutdown.
  current=$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null) || return 1
  [[ $current == "$tick" && /proc/$pid/exe -ef $BIN/$exe ]]
}

stop_ranks() {
  local pid tick exe attempt live
  [[ -s $STATE/ranks ]] || return 0
  while read -r pid tick exe; do
    if rank_alive "$pid" "$tick" "$exe"; then
      ps -o pid,pgid,user,args -p "$pid" || continue
      if rank_alive "$pid" "$tick" "$exe"; then kill -TERM "$pid" || ! rank_alive "$pid" "$tick" "$exe"; fi
    fi
  done < "$STATE/ranks"
  for ((attempt=0; attempt<90; attempt++)); do
    live=0
    while read -r pid tick exe; do
      if rank_alive "$pid" "$tick" "$exe"; then live=1; fi
    done < "$STATE/ranks"
    if ((live == 0)); then rm -f "$STATE/ranks"; return 0; fi
    sleep 1
  done
  echo 'A rank is still shutting down. Inspect .runtime/logs before restarting.' >&2
  return 1
}

check_ranks() {
  local pid tick exe n=0
  while read -r pid tick exe; do
    rank_alive "$pid" "$tick" "$exe" || return 1
    n=$((n + 1))
  done < "$STATE/ranks"
  ((n == TP))
}
