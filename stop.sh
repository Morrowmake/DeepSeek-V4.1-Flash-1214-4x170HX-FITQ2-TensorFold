#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
source scripts/ranks.sh
exec 9>"$STATE/server.lock"
flock -n 9 || die 'Launcher busy.'
stop_ranks
echo 'Server stopped.'
