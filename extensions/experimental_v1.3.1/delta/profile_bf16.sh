set -eu
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 EXTRA=excluded
log=delta/logs/warmbf16_$(date +%s).log
echo "$(date -u -Iseconds) start $log" >>delta/logs/events
rc=0
PROFILE_ONLY=1 timeout 360 "$G" -u delta/run.py qbf16 2 >"$log" 2>&1 || rc=$?
echo "$(date -u -Iseconds) exit $rc $log" >>delta/logs/events
exit "$rc"
