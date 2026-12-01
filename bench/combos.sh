#!/usr/bin/env bash
# Комбинации методов: карта mixed-precision задаёт, какие матрицы в Q8_0, а блоки Q4_0 берутся у донора
# (GPTQ или imatrix). Нужны артефакты bench/run.sh. Запуск из корня репозитория:
#   nohup bash bench/combos.sh > combos.log 2>&1 &     # в конце лога "ALL DONE"
# CPU не меряем: скорость зависит только от типов тензоров, а они у комбинации те же, что у её карты (см. bench/results/cpu).
set -euxo pipefail

ROOT=$(pwd)
DATA=$ROOT/../asr_data
HF=$ROOT/../whisper-small
OUT=$ROOT/bench/results/combos
M=$ROOT/bench/models
MP=$ROOT/mixed-precision
CQ=$ROOT/whisper.cpp/build/bin/whisper-quantize
CLI=$MP/.work/whisper.cpp/build-cuda/bin/whisper-cli
LIB=$MP/.work/whisper.cpp/build-cuda/ggml/src/libggml-base.so
F16=$MP/.work/models/fp16.bin
MAPS="enc_ffn encoder dec_ffn m3_enc1"

for f in $CQ $CLI $F16 $M/gptq64.bin $ROOT/whisper.cpp/stats.bin; do
  [ -e "$f" ] || { echo "missing $f (сначала bench/run.sh)" >&2; exit 1; }
done
mkdir -p $OUT

# 1. Доноры Q4_0 из калибровочного квантователя: B4 — оптимизатор без статистик, C4 — с imatrix. g64 — GPTQ (энкодер).
(cd $ROOT/whisper.cpp
 $CQ $F16 $M/B4.bin q4_0 --imatrix-ones > $M/B4.log 2>&1
 $CQ $F16 $M/C4.bin q4_0 --imatrix stats.bin > $M/C4.log 2>&1)
test "$(grep -c '\[ones\]' $M/B4.log)" = 193
test "$(grep -c '\[stats\]' $M/C4.log)" = 192
ln -sf $M/gptq64.bin $M/g64.bin

# 2. Карта × донор. Экспортёр отказывается, если донор покрывает не все тензоры Q4_0 карты.
for m in $MAPS; do
  for d in g64 B4 C4; do
    (cd $MP && uv run scripts/export_model.py policies/$m.json $M/${m}_$d.bin --library $LIB --donor $M/$d.bin)
  done
done

# 3. Оценка на GPU с fallback, три окна; рядом опорные модели из run.sh, чтобы сравнения шли в одном прогоне.
NAMES="fp16 q4_0 q8_0 g64 B4 C4 $MAPS $(for m in $MAPS; do echo ${m}_g64 ${m}_B4 ${m}_C4; done)"
MODELS=$(for n in $NAMES; do echo $M/$n.bin; done)
sha256sum $MODELS > $OUT/sha256.txt
PAIRS=""
for w in "" +mp768 +gptq; do
  PAIRS="$PAIRS q4_0$w:B4$w q4_0$w:C4$w q4_0$w:g64$w B4$w:C4$w g64$w:C4$w"
  for m in $MAPS; do
    PAIRS="$PAIRS $m$w:${m}_g64$w $m$w:${m}_B4$w $m$w:${m}_C4$w ${m}_g64$w:${m}_C4$w fp16$w:${m}_C4$w q8_0$w:${m}_C4$w"
  done
done
python calib/evaluate.py --cli $CLI --hf $HF --manifests $DATA/dev_en.tsv $DATA/dev_ru.tsv \
  --models $(for m in $MODELS; do echo $m $m@mp768 $m@gptq; done) --compare $PAIRS --fallback --out $OUT

echo "ALL DONE"
