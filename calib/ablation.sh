#!/usr/bin/env bash
set -euo pipefail

FMT=${1:-q4_1}
case $FMT in
  q4_1) SUF= ;;
  q5_1) SUF=_q5 ;;
  *) echo "unknown format: $FMT" >&2; exit 1 ;;
esac
CALIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$CALIB")
RUN=${CALIB_RUN_DIR:-.work/calib}
[[ $RUN == /* ]] || RUN="$ROOT/$RUN"
MAIN="$RUN/main"
RUNTIME="$ROOT/whisper.cpp"
DATA="$ROOT/../asr_data"
F16="$RUNTIME/ggml-model.bin"
A="$MAIN/A$SUF.bin"
B="$MAIN/B$SUF.bin"

for f in "$F16" "$A" "$B" "$MAIN/stats.json" "$MAIN/stats_dev.npz" "$DATA/calib.txt" "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
[ "$(wc -l < "$DATA/calib.txt")" -eq 200 ] || { echo "calib.txt must have 200 lines" >&2; exit 1; }
PY=(uv run --no-project python)
HF=$("${PY[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$MAIN/stats.json")
OUT="$RUN/ablation_$FMT"
mkdir "$OUT"
cd "$OUT"

MODELS=()
PAIRS=()
for n in 20 50 200; do
  head -n "$n" "$DATA/calib.txt" > "calib_$n.txt"
  "${PY[@]}" "$CALIB/collect_stats.py" --model "$HF" --audio-list "calib_$n.txt" --out "stats_cal$n"
  "${PY[@]}" "$CALIB/npz_to_imatrix.py" "stats_cal$n.npz" "stats_cal$n.bin"

  C=C${SUF}_cal$n
  "$RUNTIME/build/bin/whisper-quantize" "$F16" "$C.bin" "$FMT" --imatrix "stats_cal$n.bin" > "$C.log" 2>&1
  [ "$(grep -c '\[stats\]' "$C.log")" -eq 192 ] || { echo "$C: expected 192 [stats] tensors, see $C.log" >&2; exit 1; }
  "${PY[@]}" "$CALIB/layer_error.py" --f16 "$F16" --models "$A" "$B" "$C.bin" \
    --stats "heldout=$MAIN/stats_dev.npz" --out "layer_cal$n"
  MODELS+=("$C.bin")
  PAIRS+=("B$SUF:$C" "A$SUF:$C")
done
PAIRS+=("C${SUF}_cal20:C${SUF}_cal200" "C${SUF}_cal50:C${SUF}_cal200")
sha256sum "$F16" "$A" "$B" "${MODELS[@]}" stats_cal{20,50,200}.bin > sha256.txt
EVAL=("${PY[@]}" "$CALIB/evaluate.py" --cli "$RUNTIME/build/bin/whisper-cli" --hf "$HF"
      --models "$F16" "$A" "$B" "${MODELS[@]}" --compare "${PAIRS[@]}" --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv")
"${EVAL[@]}" --out gpu
"${EVAL[@]}" --fallback --out gpu_fallback
echo "ALL DONE"
