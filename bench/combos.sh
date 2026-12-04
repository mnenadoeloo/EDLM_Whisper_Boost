#!/usr/bin/env bash
# Комбинации карт и донорских Q4-блоков после базового этапа. Запуск: bash bench/combos.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

OUT="$RESULTS/combos"
CQ="$ROOT/whisper.cpp/build/bin/whisper-quantize"
CLI="$MP/.work/whisper.cpp/build-cuda/bin/whisper-cli"
LIB="$MP/.work/whisper.cpp/build-cuda/ggml/src/libggml-base.so"
F16="$M/fp16.bin"
MAPS=(enc_ffn encoder dec_ffn m3_enc1)
COMBINATIONS=()
OUTPUT_MODELS=("$M/B4.bin" "$M/C4.bin" "$M/g64.bin")
for m in "${MAPS[@]}"; do
  for d in g64 B4 C4; do
    COMBINATIONS+=("${m}_$d")
    OUTPUT_MODELS+=("$M/${m}_$d.bin")
  done
done
model_arguments fp16 q4_0 q8_0 "${MAPS[@]}"
require_files "$CQ" "$CLI" "$LIB" "$M/gptq64.bin" "$M/stats.bin" "${MODELS[@]}" \
  "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" "$HF/normalizer.json"
begin_stage combos "$OUT" "${OUTPUT_MODELS[@]}"
set -x
mkdir "$OUT"

# 1. B4 — оптимизатор без статистик, C4 — с imatrix. g64 — GPTQ на матрицах энкодера.
"$CQ" "$F16" "$M/B4.bin" q4_0 --imatrix-ones > "$LOGS/B4.log" 2>&1
"$CQ" "$F16" "$M/C4.bin" q4_0 --imatrix "$M/stats.bin" > "$LOGS/C4.log" 2>&1
test "$(grep -c '\[ones\]' "$LOGS/B4.log")" = 193
test "$(grep -c '\[stats\]' "$LOGS/C4.log")" = 192
ln -s "$M/gptq64.bin" "$M/g64.bin"

# 2. Экспортёр проверяет типы и покрытие тензоров донора.
for m in "${MAPS[@]}"; do
  for d in g64 B4 C4; do
    (cd "$MP" && uv run scripts/export_model.py "policies/$m.json" "$M/${m}_$d.bin" --library "$LIB" --donor "$M/$d.bin")
  done
done

# 3. Сравнение на GPU с fallback, три окна, общий набор записей.
model_arguments fp16 q4_0 q8_0 g64 B4 C4 "${MAPS[@]}" "${COMBINATIONS[@]}"
sha256sum "${MODELS[@]}" > "$OUT/sha256.txt"
PAIRS=()
for w in "" +mp768 +gptq; do
  PAIRS+=("q4_0$w:B4$w" "q4_0$w:C4$w" "q4_0$w:g64$w" "B4$w:C4$w" "g64$w:C4$w")
  for m in "${MAPS[@]}"; do
    PAIRS+=("$m$w:${m}_g64$w" "$m$w:${m}_B4$w" "$m$w:${m}_C4$w" "${m}_g64$w:${m}_C4$w"
            "fp16$w:${m}_C4$w" "q8_0$w:${m}_C4$w")
  done
done
"${PY[@]}" calib/evaluate.py --cli "$CLI" --hf "$HF" --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" \
  --models "${WINDOWED[@]}" --compare "${PAIRS[@]}" --fallback --out "$OUT"
echo "ALL DONE"
