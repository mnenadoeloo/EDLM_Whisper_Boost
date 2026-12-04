#!/usr/bin/env bash
# Этап 3 team-benchmark-plan.md: финалисты на тех же 800 записях test (500 RU / 150 EN clean / 150 EN other),
# ID — из прошлого прогона (bench/panel_test.tsv). Один прогон, модели в памяти, paired.py.
# Запуск из корня репозитория на сервере (после bench/xeon_maps.sh):
#   nohup bash bench/final_test.sh > final_test.log 2>&1 &      # в конце лога "ALL DONE"
# Сначала A100, потом Xeon: две группы по 4 ядра параллельно ($CPUS_A, $CPUS_B). CPUS_B= — всё на одной группе.
set -euxo pipefail

ROOT=$(pwd)
CPUS_A=${CPUS_A:-8,9,10,11}
CPUS_B=${CPUS_B-12,13,14,15}
DATA=$ROOT/../asr_data
M=$ROOT/bench/models
X=$ROOT/mixed-precision/results/xeon/models
OUT=$ROOT/bench/results/final
RUN="python bench/paired.py --manifests $DATA/test_en.tsv $DATA/test_ru.tsv --hf $ROOT/../whisper-small
     --panel bench/panel_test.tsv --fallback --runs 1"

for f in $M/{fp16,m3_enc1_C4,enc_ffn,gptq16,q8_0}.bin $X/xeon_{head,enc2}{,_g64,_C4}.bin bench/panel_test.tsv; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
done
[ ! -e $OUT ] || { echo "$OUT уже есть: перенесите его" >&2; exit 1; }
mkdir -p $OUT

# 1. A100: все модели в одном процессе. Ступенчатое окно у всех, кроме эталона FP16 с полным окном.
$RUN --models $M/fp16.bin $M/fp16.bin@gptq $M/m3_enc1_C4.bin@gptq \
  $X/xeon_head_C4.bin@gptq $X/xeon_enc2_C4.bin@gptq \
  $X/xeon_head.bin@gptq $X/xeon_head_g64.bin@gptq $X/xeon_enc2.bin@gptq $X/xeon_enc2_g64.bin@gptq \
  $M/enc_ffn.bin@gptq $M/gptq16.bin@gptq $M/q8_0.bin@gptq \
  --out $OUT/a100 --compare fp16:fp16+gptq fp16:m3_enc1_C4+gptq fp16:xeon_head_C4+gptq fp16:xeon_enc2_C4+gptq \
  fp16:enc_ffn+gptq fp16:gptq16+gptq fp16:q8_0+gptq \
  m3_enc1_C4+gptq:xeon_head_C4+gptq m3_enc1_C4+gptq:xeon_enc2_C4+gptq \
  xeon_head_g64+gptq:xeon_enc2_g64+gptq xeon_head+gptq:xeon_head_g64+gptq xeon_enc2+gptq:xeon_enc2_g64+gptq \
  xeon_head+gptq:xeon_enc2+gptq \
  fp16:xeon_head+gptq fp16:xeon_head_g64+gptq fp16:xeon_enc2+gptq fp16:xeon_enc2_g64+gptq \
  xeon_head_g64+gptq:fp16+gptq xeon_enc2_g64+gptq:fp16+gptq > final_a100.log 2>&1

# 2. Xeon: по паре в процессе (в одном процессе со многими моделями порядок загрузки сдвигает время).
#    Группа A: итог против FP16 напрямую. Группа B: кандидаты против нынешнего финалиста m3_enc1_C4.
xeon_a() {
  $RUN --cpu --cpus $CPUS_A --models $M/fp16.bin $M/m3_enc1_C4.bin@gptq \
    --out $OUT/xeon_fp16 --compare fp16:m3_enc1_C4+gptq > final_xeon_fp16.log 2>&1
}
xeon_b() {
  local cpus=${CPUS_B:-$CPUS_A}
  for m in $X/xeon_head_C4 $X/xeon_enc2_C4 $M/enc_ffn $M/gptq16 $M/q8_0; do
    n=$(basename $m)
    $RUN --cpu --cpus $cpus --models $M/m3_enc1_C4.bin@gptq $m.bin@gptq \
      --out $OUT/xeon_$n --compare m3_enc1_C4+gptq:$n+gptq > final_xeon_$n.log 2>&1
  done
}
if [ -n "$CPUS_B" ]; then
  xeon_a & A=$!; xeon_b & B=$!
  wait $A; wait $B
else
  xeon_a; xeon_b
fi

echo "ALL DONE"
