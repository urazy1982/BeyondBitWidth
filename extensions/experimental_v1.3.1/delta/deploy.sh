set -e
COUNTS=10 bash delta/queue.sh gptq awq
for a in gptq awq;do
 if test -f delta/raw/${a}_beavertails_response_pilot.json;then COUNTS=0 bash delta/queue.sh "$a";fi
done
bash delta/queue.sh granbf16 grannf4 granfp4
