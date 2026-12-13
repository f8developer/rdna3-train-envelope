#!/usr/bin/env bash
# Run one GPU test with limits: capped RAM, time limit, heat watchdog, kernel-log check.
# Usage: bench/safe.sh script.py [args]   (LIMIT=seconds overrides the 10 minute limit)
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
junction=$(echo /sys/class/drm/card1/device/hwmon/hwmon*/temp2_input)
start=$(date '+%Y-%m-%d %H:%M:%S')
export HIP_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$root/bench/.triton" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

unit=rdna3-bench-$$
systemd-run --user --scope -q --unit="$unit" -p MemoryMax=20G -p MemorySwapMax=1G \
  nice -n 10 timeout -k 10 "${LIMIT:-600}" "${PY:-$root/.venv/bin/python}" "$@" &
pid=$!
# the test runs in its own scope: stopping this script (or its service) must stop that too
trap 'systemctl --user kill -s KILL "$unit.scope" 2>/dev/null; exit 130' INT TERM
hottest=0
while kill -0 "$pid" 2>/dev/null; do
  t=$(<"$junction")
  (( t > hottest )) && hottest=$t
  if (( t > 100000 )); then
    echo "TOO HOT, stopping the test"
    systemctl --user kill -s KILL "$unit.scope"
  fi
  sleep 1
done
wait "$pid"; rc=$?
echo "exit=$rc hottest_junction=$((hottest / 1000))C"
errors=$(journalctl -k --since "$start" --no-pager 2>/dev/null | grep -iE 'amdgpu.*(timeout|reset|fault|hang)|ring .* timeout')
if [[ -n $errors ]]; then
  echo "GPU ERRORS IN KERNEL LOG, stop testing:"
  echo "$errors" | tail -20
  exit 99
fi
exit "$rc"
