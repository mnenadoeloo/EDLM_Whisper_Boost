#!/usr/bin/env bash
# Первоначальный test для кандидатов из run.sh и combos.sh. Запуск: bash bench/test.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

CPUS=${CPUS:-8,9,10,11}
OUT="$RESULTS/test"
CLI="$MP/.work/whisper.cpp/build-cuda/bin/whisper-cli"
model_arguments fp16 q8_0 q4_0 m3_enc1 encoder_C4 m3_enc1_C4
require_files "$CLI" "$HF/normalizer.json" "${MODELS[@]}"
begin_stage test "$OUT"
set -x
mkdir "$OUT"

# 1. LibriSpeech test-clean/test-other по 150 записей, Golos farfield test 500 (seed 42).
[[ -f "$DATA/test_ru.tsv" ]] || "${PY[@]}" calib/prepare_data.py --out "$DATA" --test
require_files "$DATA/test_en.tsv" "$DATA/test_ru.tsv"
sha256sum "${MODELS[@]}" > "$OUT/sha256.txt"

# 2. GPU с fallback в трёх окнах, CPU на 50 файлах каждого набора.
PAIRS=()
for w in "" +mp768 +gptq; do
  PAIRS+=("fp16$w:encoder_C4$w" "q8_0$w:encoder_C4$w" "fp16$w:m3_enc1_C4$w"
          "m3_enc1$w:m3_enc1_C4$w" "q4_0$w:m3_enc1_C4$w")
done
EVAL=("${PY[@]}" calib/evaluate.py --cli "$CLI" --hf "$HF" --manifests "$DATA/test_en.tsv" "$DATA/test_ru.tsv" --fallback)
"${EVAL[@]}" --models "${WINDOWED[@]}" --compare "${PAIRS[@]}" --out "$OUT/gpu_fallback"
"${EVAL[@]}" --models "${WINDOWED[@]}" --cpu --cpus "$CPUS" --limit 50 --out "$OUT/cpu"
echo "ALL DONE"
