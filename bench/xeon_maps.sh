#!/usr/bin/env bash
# Этап 2б team-benchmark-plan.md: карты Q4/Q8 по профилю Xeon, каждая в RTN, GPTQ (g64) и C4.
# Запуск из корня репозитория на сервере с A100 и Xeon:
#   nohup bash bench/xeon_maps.sh > xeon_maps.log 2>&1 &      # в конце лога "ALL DONE"
# Всё идёт последовательно: CPU-часть на 4 ядрах $CPUS с nice, GPU-часть — один процесс на A100.
set -euxo pipefail

ROOT=$(pwd)
CPUS=${CPUS:-8,9,10,11}
DATA=$ROOT/../asr_data
HF=$ROOT/../whisper-small
M=$ROOT/bench/models
MP=$ROOT/mixed-precision
B=$MP/.work/whisper.cpp/build-cuda
LIB=$B/ggml/src/libggml-base.so
X=$MP/results/xeon          # профиль, политики, candidates.csv; модели в $X/models (*.bin не в git)
OUT=$ROOT/bench/results/xeon_maps
PIN="taskset -c $CPUS nice"

for f in $B/bin/whisper-cli $LIB $MP/.work/models/fp16.bin $M/fp16.bin $M/q4_0.bin $M/q5_0.bin $M/q8_0.bin \
         $M/g64.bin $M/C4.bin $M/m3_enc1.bin $M/m3_enc1_g64.bin $M/m3_enc1_C4.bin bench/panel_dev25.tsv; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
done
[ ! -e $OUT ] && [ ! -e $X ] || { echo "$OUT или $X уже есть: перенесите их, чтобы не смешать прогоны" >&2; exit 1; }
mkdir -p $X $OUT
cp $MP/results/m3/calibration-steps.csv $X/   # число шагов декодера не зависит от устройства

# 1. Профиль mul_mat на Xeon: Q4/Q5/Q8, формы Whisper, 3 блока × 7 замеров (как для M3).
(cd $MP && WHISPER_M3_RESULTS=$X WHISPER_BUILD=$B WHISPER_PROFILE_MODELS=$M $PIN uv run research/profile_m3.py)

# 2. Карты по профилю (тот же бюджет и перебор, что у m3_*), экспорт RTN.
(cd $MP && WHISPER_M3_RESULTS=$X WHISPER_MAP_PREFIX=xeon_ WHISPER_LIBRARY=$LIB $PIN uv run research/m3_maps.py)
MAPS=$(tail -n +2 $X/candidates.csv | cut -d, -f1)

# 3. Те же карты с донорскими блоками Q4: GPTQ (g64) и калибровка C4.
for m in $MAPS; do
  for d in g64 C4; do
    (cd $MP && $PIN uv run scripts/export_model.py $X/policies/$m.json $X/models/${m}_$d.bin --library $LIB --donor $M/$d.bin)
  done
done
sha256sum $M/m3_enc1*.bin $X/models/*.bin > $OUT/sha256.txt

# 4. WER на A100: эталон FP16 с полным окном первым; кандидаты со ступенчатым.
REF="fp16 m3_enc1 m3_enc1_g64 m3_enc1_C4"
MODELS="$M/fp16.bin $(for n in $REF; do echo $M/$n.bin@gptq; done) $(for m in $MAPS; do for s in "" _g64 _C4; do echo $X/models/$m$s.bin@gptq; done; done)"
PAIRS=$(for m in $MAPS; do echo m3_enc1+gptq:$m+gptq m3_enc1_g64+gptq:${m}_g64+gptq m3_enc1_C4+gptq:${m}_C4+gptq $m+gptq:${m}_g64+gptq; done)
python calib/evaluate.py --cli $B/bin/whisper-cli --hf $HF --manifests $DATA/dev_en.tsv $DATA/dev_ru.tsv \
  --models $MODELS --compare $PAIRS --fallback --out $OUT/a100_wer

# 5. Скорость на Xeon: каждая карта RTN в паре с m3_enc1, отдельным процессом (порядок загрузки сдвигает время),
#    ступенчатое окно, панель 25 × 3, 3 прогона. Донорские версии не меряем: типы те же (B4→C4 0,99×, RTN→g64 1,02×).
for m in $MAPS; do
  if cmp -s $X/models/$m.bin $M/m3_enc1.bin; then echo "$m совпадает с m3_enc1, пропуск"; continue; fi
  python bench/paired.py --models $M/m3_enc1.bin@gptq $X/models/$m.bin@gptq \
    --manifests $DATA/dev_en.tsv $DATA/dev_ru.tsv --hf $HF --panel bench/panel_dev25.tsv --fallback \
    --cpu --cpus $CPUS --out $OUT/xeon_$m --compare m3_enc1+gptq:$m+gptq
done

echo "ALL DONE"
