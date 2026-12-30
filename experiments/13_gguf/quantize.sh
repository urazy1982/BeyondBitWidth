set -eu
for format in Q4_0 IQ4_NL; do
 test ! -e "$1/$format.gguf"
 timeout 900 llama-quantize "$1/guard.gguf" "$1/$format.gguf" "$format" 6
done
