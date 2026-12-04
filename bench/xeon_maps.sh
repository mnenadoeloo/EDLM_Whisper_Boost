#!/usr/bin/env bash
# Карты Q4/Q8 для Xeon: RTN, GPTQ (g64) и C4. Запуск после combos.sh: bash bench/xeon_maps.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

CPUS=${CPUS:-8,9,10,11}
B="$MP/.work/whisper.cpp/build-cuda"
LIB="$B/ggml/src/libggml-base.so"
OUT="$RESULTS/xeon_maps"
PIN=(taskset -c "$CPUS" nice)

require_files "$B/bin/whisper-cli" "$LIB" "$MP/.work/models/fp16.bin" \
  "$M"/{fp16,q4_0,q5_0,q8_0,g64,C4,m3_enc1,m3_enc1_g64,m3_enc1_C4}.bin \
  bench/panel_dev25.tsv "$MP/results/m3/calibration-steps.csv" "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" "$HF/normalizer.json"
begin_stage xeon_maps "$OUT" "$X"
set -x
mkdir "$X" "$OUT"
cp "$MP/results/m3/calibration-steps.csv" "$X/"

# 1. Профиль mul_mat на Xeon: Q4/Q5/Q8, формы Whisper, 3 блока × 7 замеров.
(cd "$MP" && WHISPER_M3_RESULTS="$X" WHISPER_BUILD="$B" WHISPER_PROFILE_MODELS="$M" "${PIN[@]}" uv run research/profile_m3.py)

# 2. Выбор карт с тем же бюджетом, что у M3, и экспорт RTN.
(cd "$MP" && WHISPER_M3_RESULTS="$X" WHISPER_MAP_PREFIX=xeon_ WHISPER_LIBRARY="$LIB" "${PIN[@]}" uv run research/m3_maps.py)
MAPS=()
while IFS=, read -r name rest; do
  [[ "$name" == model ]] || MAPS+=("$name")
done < "$X/candidates.csv"

# 3. Те же карты с донорами Q4: GPTQ и калибровка C4.
for m in "${MAPS[@]}"; do
  for d in g64 C4; do
    (cd "$MP" && "${PIN[@]}" uv run scripts/export_model.py "$X/policies/$m.json" "$X/models/${m}_$d.bin" --library "$LIB" --donor "$M/$d.bin")
  done
done
sha256sum "$M"/m3_enc1*.bin "$X"/models/*.bin > "$OUT/sha256.txt"

# 4. WER на A100: эталон FP16 с полным окном первым; кандидаты со ступенчатым.
MODELS=("$M/fp16.bin")
for n in fp16 m3_enc1 m3_enc1_g64 m3_enc1_C4; do MODELS+=("$M/$n.bin@gptq"); done
PAIRS=()
for m in "${MAPS[@]}"; do
  for s in "" _g64 _C4; do MODELS+=("$X/models/$m$s.bin@gptq"); done
  PAIRS+=("m3_enc1+gptq:$m+gptq" "m3_enc1_g64+gptq:${m}_g64+gptq" "m3_enc1_C4+gptq:${m}_C4+gptq"
          "$m+gptq:${m}_g64+gptq")
done
"${PY[@]}" calib/evaluate.py --cli "$B/bin/whisper-cli" --hf "$HF" --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" \
  --models "${MODELS[@]}" --compare "${PAIRS[@]}" --fallback --out "$OUT/a100_wer"

# 5. Каждая RTN-карта в паре с m3_enc1, по 25 записей на корпус, три прохода.
for m in "${MAPS[@]}"; do
  if cmp -s "$X/models/$m.bin" "$M/m3_enc1.bin"; then echo "$m совпадает с m3_enc1, пропуск"; continue; fi
  "${PY[@]}" bench/paired.py --models "$M/m3_enc1.bin@gptq" "$X/models/$m.bin@gptq" \
    --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" --hf "$HF" --panel bench/panel_dev25.tsv --fallback \
    --cpu --cpus "$CPUS" --out "$OUT/xeon_$m" --compare "m3_enc1+gptq:$m+gptq"
done
echo "ALL DONE"
