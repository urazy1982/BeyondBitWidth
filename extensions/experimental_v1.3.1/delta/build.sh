set -eu
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for a; do
 log=delta/logs/build_${a}_$(date +%s).log
 echo "$(date -u -Iseconds) start $log" >>delta/logs/events
 rc=0
 timeout 5400 "$G" -u delta/quant.py "$a" >"$log" 2>&1 || rc=$?
 echo "$(date -u -Iseconds) exit $rc $log" >>delta/logs/events
done
