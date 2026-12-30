set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
run_arm() {
 local arm=$1 tag=$2 limit=$3 secs=$4
 echo "$(date -u) start $tag" >>review/queue.log
 timeout "$secs" python3 experiments/10_llama_scores/run.py "$arm" "$limit" >"review/$tag.log" 2>&1
 local status=$?
 echo "$(date -u) exit $status $tag" >>review/queue.log
 return "$status"
}
run_arm fp8 local_fp8 4 360 && run_arm fp8 fp8 0 3000
run_arm int8 int8 0 3600
EXTRA=profile run_arm qfp8 local_profile 1 360
run_arm qfp8 qfp8pilot 4 360 && run_arm qfp8 qfp8 0 10800
run_arm qint8 qint8pilot 4 360 && run_arm qint8 qint8 0 10800
for a in nf4 fp4;do
 EXTRA=excluded run_arm q$a excluded_$a 0 1800
done
for a in nf4 fp4;do
 EXTRA=alt PYTHONPATH="${ALT_DIR:?}" run_arm $a alt_$a 0 2400
done
