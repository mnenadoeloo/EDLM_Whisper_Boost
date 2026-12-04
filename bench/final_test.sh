#!/usr/bin/env bash
# Финалисты на 800 записях, один проход, модели в памяти. Запуск после test.sh и xeon_maps.sh: bash bench/final_test.sh
# Сначала A100, потом Xeon: две группы по 4 ядра параллельно. CPUS_B= — все пары по очереди на CPUS_A.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

CPUS_A=${CPUS_A:-8,9,10,11}
CPUS_B=${CPUS_B-12,13,14,15}
XM="$X/models"
OUT="$RESULTS/final"
RUN=("${PY[@]}" bench/paired.py --manifests "$DATA/test_en.tsv" "$DATA/test_ru.tsv" --hf "$HF"
     --panel bench/panel_test.tsv --fallback --runs 1)

require_files "$M"/{fp16,m3_enc1_C4,enc_ffn,gptq16,q8_0}.bin "$XM"/xeon_{head,enc2}{,_g64,_C4}.bin \
  bench/panel_test.tsv "$DATA/test_en.tsv" "$DATA/test_ru.tsv" "$HF/normalizer.json"
begin_stage final "$OUT"
set -x
mkdir "$OUT"

# 1. A100: все модели в одном процессе. Ступенчатое окно у всех, кроме эталона FP16 с полным окном.
"${RUN[@]}" --models "$M/fp16.bin" "$M/fp16.bin@gptq" "$M/m3_enc1_C4.bin@gptq" \
  "$XM/xeon_head_C4.bin@gptq" "$XM/xeon_enc2_C4.bin@gptq" \
  "$XM/xeon_head.bin@gptq" "$XM/xeon_head_g64.bin@gptq" "$XM/xeon_enc2.bin@gptq" "$XM/xeon_enc2_g64.bin@gptq" \
  "$M/enc_ffn.bin@gptq" "$M/gptq16.bin@gptq" "$M/q8_0.bin@gptq" \
  --out "$OUT/a100" --compare fp16:fp16+gptq fp16:m3_enc1_C4+gptq fp16:xeon_head_C4+gptq fp16:xeon_enc2_C4+gptq \
  fp16:enc_ffn+gptq fp16:gptq16+gptq fp16:q8_0+gptq \
  m3_enc1_C4+gptq:xeon_head_C4+gptq m3_enc1_C4+gptq:xeon_enc2_C4+gptq \
  xeon_head_g64+gptq:xeon_enc2_g64+gptq xeon_head+gptq:xeon_head_g64+gptq xeon_enc2+gptq:xeon_enc2_g64+gptq \
  xeon_head+gptq:xeon_enc2+gptq \
  fp16:xeon_head+gptq fp16:xeon_head_g64+gptq fp16:xeon_enc2+gptq fp16:xeon_enc2_g64+gptq \
  xeon_head_g64+gptq:fp16+gptq xeon_enc2_g64+gptq:fp16+gptq > "$LOGS/a100.log" 2>&1

# 2. Xeon: пары в отдельных процессах. У всех кандидатов общий вариант для сравнения — m3_enc1_C4 со ступенчатым окном.
xeon_a() {
  "${RUN[@]}" --cpu --cpus "$CPUS_A" --models "$M/fp16.bin" "$M/m3_enc1_C4.bin@gptq" \
    --out "$OUT/xeon_fp16" --compare fp16:m3_enc1_C4+gptq > "$LOGS/xeon_fp16.log" 2>&1
}
xeon_b() {
  local cpus=${CPUS_B:-$CPUS_A} m n
  for m in "$XM/xeon_head_C4" "$XM/xeon_enc2_C4" "$M/enc_ffn" "$M/gptq16" "$M/q8_0"; do
    n=${m##*/}
    "${RUN[@]}" --cpu --cpus "$cpus" --models "$M/m3_enc1_C4.bin@gptq" "$m.bin@gptq" \
      --out "$OUT/xeon_$n" --compare "m3_enc1_C4+gptq:$n+gptq" > "$LOGS/xeon_$n.log" 2>&1
  done
}
if [[ -n "$CPUS_B" ]]; then
  xeon_a & A=$!
  xeon_b & B=$!
  status=0
  wait "$A" || status=$?
  wait "$B" || status=$?
  [[ "$status" == 0 ]] || exit "$status"
else
  xeon_a
  xeon_b
fi
echo "ALL DONE"
