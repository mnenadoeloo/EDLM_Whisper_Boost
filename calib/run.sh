#!/usr/bin/env bash
set -euxo pipefail

CALIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$CALIB")
RUN=${CALIB_RUN_DIR:-.work/calib}
[[ $RUN == /* ]] || RUN="$ROOT/$RUN"
RUNTIME="$ROOT/whisper.cpp"
DATA="$ROOT/../asr_data"
HF="$ROOT/../whisper-small"
F16="$RUNTIME/ggml-model.bin"
Q="$RUNTIME/build/bin/whisper-quantize"
CLI="$RUNTIME/build/bin/whisper-cli"
CPUS=${CPUS:-8,9,10,11}

for f in "$F16" "$Q" "$CLI" "$DATA/calib.txt" "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
mkdir -p "$RUN"
mkdir "$RUN/main"
cd "$RUN/main"

PY=(uv run --no-project python)
"${PY[@]}" "$CALIB/collect_stats.py" --model "$HF" --audio-list "$DATA/calib.txt" --out stats
"${PY[@]}" "$CALIB/npz_to_imatrix.py" stats.npz stats.bin
awk -F'\t' '{print $1"\t"$5}' "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" > dev_stats.txt
"${PY[@]}" "$CALIB/collect_stats.py" --model "$HF" --audio-list dev_stats.txt --out stats_dev

"$Q" "$F16" A.bin q4_1 > A.log 2>&1
"$Q" "$F16" B.bin q4_1 --imatrix-ones > B.log 2>&1
"$Q" "$F16" C.bin q4_1 --imatrix stats.bin > C.log 2>&1
"$Q" "$F16" A_q5.bin q5_1 > A_q5.log 2>&1
"$Q" "$F16" B_q5.bin q5_1 --imatrix-ones > B_q5.log 2>&1
"$Q" "$F16" C_q5.bin q5_1 --imatrix stats.bin > C_q5.log 2>&1
for m in B B_q5; do test "$(grep -c '\[ones\]' "$m.log")" = 193; done
for m in C C_q5; do test "$(grep -c '\[stats\]' "$m.log")" = 192; done
"${PY[@]}" "$CALIB/test_axis.py" --quantize "$Q" --f16 "$F16" --hf "$HF"

MODELS=("$F16" A.bin B.bin C.bin A_q5.bin B_q5.bin C_q5.bin)
sha256sum "${MODELS[@]}" stats.bin > sha256.txt
"${PY[@]}" "$CALIB/layer_error.py" --f16 "$F16" --models A.bin B.bin C.bin \
  --stats calib=stats.npz heldout=stats_dev.npz --out layer_q4_1
"${PY[@]}" "$CALIB/layer_error.py" --f16 "$F16" --models A_q5.bin B_q5.bin C_q5.bin \
  --stats calib=stats.npz heldout=stats_dev.npz --out layer_q5_1

PAIRS=(A:B B:C A:C A_q5:B_q5 B_q5:C_q5 A_q5:C_q5 A:A_q5 B:B_q5 C:C_q5
       ggml-model:A ggml-model:B ggml-model:C ggml-model:A_q5 ggml-model:B_q5 ggml-model:C_q5)
EVAL=("${PY[@]}" "$CALIB/evaluate.py" --cli "$CLI" --hf "$HF" --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" --models "${MODELS[@]}")
"${EVAL[@]}" --compare "${PAIRS[@]}" --out gpu
"${EVAL[@]}" --compare "${PAIRS[@]}" --out gpu_fallback --fallback
"${EVAL[@]}" --cpu --cpus "$CPUS" --limit 17 --repeats 3 --fallback --out cpu

CALIB_RUN_DIR="$RUN" bash "$CALIB/ablation.sh" q4_1
echo "ALL DONE"
