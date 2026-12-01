#!/usr/bin/env bash
# Подтверждение выбора на отложенном test. Кандидаты выбраны по dev (bench/results/combos) до запуска:
#   encoder_C4 — качество (на dev не отличается от fp16), m3_enc1_C4 — скорость; опорные fp16, q8_0, q4_0, m3_enc1.
# Нужны артефакты bench/run.sh и bench/combos.sh. Запуск из корня репозитория:
#   nohup bash bench/test.sh > test.log 2>&1 &     # в конце лога "ALL DONE"
set -euxo pipefail

ROOT=$(pwd)
DATA=$ROOT/../asr_data
HF=$ROOT/../whisper-small
CPUS=${CPUS:-8,9,10,11}
OUT=$ROOT/bench/results/test
M=$ROOT/bench/models
CLI=$ROOT/mixed-precision/.work/whisper.cpp/build-cuda/bin/whisper-cli
NAMES="fp16 q8_0 q4_0 m3_enc1 encoder_C4 m3_enc1_C4"

# 1. Test-наборы: LibriSpeech test-clean/test-other по 150, Golos farfield test 500 (seed 42, как dev).
[ -f $DATA/test_ru.tsv ] || python calib/prepare_data.py --out $DATA --test
MODELS=$(for n in $NAMES; do echo $M/$n.bin; done)
for f in $CLI $MODELS; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
mkdir -p $OUT
sha256sum $MODELS > $OUT/sha256.txt

# 2. Оценка: GPU с fallback в трёх окнах (качество), CPU на 50 файлах из набора (скорость).
PAIRS=""
for w in "" +mp768 +gptq; do
  PAIRS="$PAIRS fp16$w:encoder_C4$w q8_0$w:encoder_C4$w fp16$w:m3_enc1_C4$w m3_enc1$w:m3_enc1_C4$w q4_0$w:m3_enc1_C4$w"
done
WINDOWED=$(for m in $MODELS; do echo $m $m@mp768 $m@gptq; done)
EVAL="python calib/evaluate.py --cli $CLI --hf $HF --manifests $DATA/test_en.tsv $DATA/test_ru.tsv --fallback"
$EVAL --models $WINDOWED --compare $PAIRS --out $OUT/gpu_fallback
$EVAL --models $WINDOWED --cpu --cpus $CPUS --limit 50 --out $OUT/cpu

echo "ALL DONE"
