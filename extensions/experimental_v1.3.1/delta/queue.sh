set -u
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for a;do
 case "$a" in q*) export EXTRA=excluded; n=2; secs=3600;; *) unset EXTRA; n=10; secs=5400;;esac
 for count in ${COUNTS:-$n 0};do
 log=delta/logs/${a}_${count}_$(date +%s).log
 echo "$(date -u -Iseconds) start $log" >>delta/logs/events
 timeout "$secs" "$G" -u delta/run.py "$a" "$count" >"$log" 2>&1
 rc=$?
 echo "$(date -u -Iseconds) exit $rc $log" >>delta/logs/events
 if [ $rc -ne 0 ]; then break; fi
 done
done
