set -eu
for a in Q4_0 IQ4_NL;do
 timeout 240 python3 -B experiments/13_gguf/run.py "$1/$a.gguf" 4 >"review/gguf_${a}_pilot.log" 2>&1
done
for a in Q4_0 IQ4_NL;do
 timeout 2400 python3 -B experiments/13_gguf/run.py "$1/$a.gguf" 0 >"review/gguf_$a.log" 2>&1
done
