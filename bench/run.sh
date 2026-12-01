#!/usr/bin/env bash
# Общий замер всех методов на одном железе и одной выборке. Запуск из корня репозитория:
#   nohup bash bench/run.sh > bench.log 2>&1 &     # в конце лога "ALL DONE"
set -euxo pipefail

ROOT=$(pwd)
DATA=$ROOT/../asr_data
HF=$ROOT/../whisper-small
CPUS=${CPUS:-8,9,10,11}
OUT=$ROOT/bench/results
M=$ROOT/bench/models
MP=$ROOT/mixed-precision
GQ=$ROOT/whisper-quantization
CQ=$ROOT/whisper.cpp/build/bin/whisper-quantize   # квантователь calib с патчем imatrix

for f in $CQ $DATA/calib.txt $DATA/dev_en.tsv $DATA/dev_ru.tsv $HF/normalizer.json; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
done
mkdir -p $M $OUT

# 1. Общий рантайм: whisper.cpp v1.8.2 + патч mixed-precision (грузит и смешанные WMP1, и обычные GGML).
#    Скрипт также скачивает FP16 ggml-small.bin и сверяет SHA-256; этот FP16 — общий источник для всех методов.
(cd $MP && uv run scripts/setup_runtime.py --backend cuda)
CLI=$MP/.work/whisper.cpp/build-cuda/bin/whisper-cli
F16=$MP/.work/models/fp16.bin
ln -sf $F16 $M/fp16.bin

# 2. mixed-precision: все карты исследования. q4_0 — равномерная Q4_0 (RTN, побайтно = штатный quantize),
#    q5_0/q8_0 — равномерные, enc_*/dec_*/encoder — одна группа в Q8_0, m3_enc1 — итоговая смешанная Q4/Q8,
#    dec_cross_grid/dec_cross_cal — подбор масштаба и калибровка трёх матриц (numpy закреплён, как в их reproduce.md).
LIB=$MP/.work/whisper.cpp/build-cuda/ggml/src/libggml-base.so
for p in q4_0 q5_0 q8_0 enc_attn enc_ffn dec_self dec_cross dec_ffn encoder m3_enc1; do
  (cd $MP && uv run scripts/export_model.py policies/$p.json $M/$p.bin --library $LIB)
done
for p in dec_cross_grid dec_cross_cal; do
  (cd $MP && uv run --python 3.12 --with numpy==2.3.3 scripts/export_model.py policies/$p.json $M/$p.bin --library $LIB)
done

# 3. GPTQ: калибровка на 16 и 64 записях LibriSpeech train, контроль — та же Q4_0.
cd $GQ
if [ ! -x .runtime/venv/bin/python ]; then
  uv venv --python 3.11 .runtime/venv   # uv сам скачает Python 3.11, если его нет в системе
  uv pip install --python .runtime/venv/bin/python -r requirements.txt
fi
[ -f .runtime/data/libri-cal/manifest.jsonl ] || .runtime/venv/bin/python fetch_asr.py .runtime/data/libri-cal \
  --split train.100 --offsets 0 3600 7200 10800 14400 18000 21600 25200
[ -f $M/gptq/gptq-q4_0-64.bin ] || .runtime/venv/bin/python calibrate.py --f16 $F16 --control $M/q4_0.bin \
  --manifest .runtime/data/libri-cal/manifest.jsonl --counts 16 64 --output-dir $M/gptq
ln -sf $M/gptq/gptq-q4_0-16.bin $M/gptq16.bin
ln -sf $M/gptq/gptq-q4_0-64.bin $M/gptq64.bin

# 4. calib: A (min-max), B (imatrix из единиц), C (imatrix из статистик) в Q4_1 и Q5_1, из того же FP16.
cd $ROOT/whisper.cpp
if [ ! -f stats.bin ]; then
  python ../calib/collect_stats.py --model $HF --audio-list $DATA/calib.txt --out stats
  python ../calib/npz_to_imatrix.py stats.npz stats.bin
fi
q() { $CQ $F16 $M/$1.bin "${@:2}" > $M/$1.log 2>&1; }
q A q4_1;    q B q4_1 --imatrix-ones;    q C q4_1 --imatrix stats.bin
q A_q5 q5_1; q B_q5 q5_1 --imatrix-ones; q C_q5 q5_1 --imatrix stats.bin
for m in B B_q5; do test "$(grep -c '\[ones\]' $M/$m.log)" = 193; done
for m in C C_q5; do test "$(grep -c '\[stats\]' $M/$m.log)" = 192; done

# 5. Оценка: все модели одним whisper-cli на одном железе. Окна: полное, mp768 (mixed-precision: по длине
#    записи, не меньше 768 позиций), gptq (whisper-quantization: до 9.5 с — 512, до 19.5 с — 1024, иначе полное).
cd $ROOT
NAMES="fp16 q4_0 q5_0 q8_0 enc_attn enc_ffn dec_self dec_cross dec_ffn encoder m3_enc1 dec_cross_grid dec_cross_cal
       gptq16 gptq64 A B C A_q5 B_q5 C_q5"
MODELS=$(for n in $NAMES; do echo $M/$n.bin; done)
WINDOWED=$(for m in $MODELS; do echo $m $m@mp768 $m@gptq; done)
sha256sum $MODELS $ROOT/whisper.cpp/stats.bin > $OUT/sha256.txt
PAIRS="fp16:q4_0 fp16:q5_0 fp16:q8_0 fp16:gptq16 fp16:gptq64 fp16:m3_enc1 fp16:A fp16:C fp16:A_q5 fp16:C_q5
       q4_0:enc_attn q4_0:enc_ffn q4_0:dec_self q4_0:dec_cross q4_0:dec_ffn q4_0:encoder
       dec_cross:dec_cross_grid dec_cross:dec_cross_cal dec_cross_grid:dec_cross_cal
       q4_0:gptq16 q4_0:gptq64 q4_0:m3_enc1 gptq64:m3_enc1
       A:B B:C A:C A_q5:B_q5 B_q5:C_q5 A_q5:C_q5
       q4_0:A q4_0:C q5_0:A_q5 q5_0:C_q5 m3_enc1:C_q5"
WPAIRS="$PAIRS $(for n in fp16 q4_0 q5_0 m3_enc1 gptq64 C C_q5; do echo $n:$n+mp768 $n:$n+gptq $n+mp768:$n+gptq; done)"
EVAL="python calib/evaluate.py --cli $CLI --hf $HF --manifests $DATA/dev_en.tsv $DATA/dev_ru.tsv"
$EVAL --models $MODELS --compare $PAIRS --out $OUT/gpu
$EVAL --models $WINDOWED --compare $WPAIRS --out $OUT/gpu_fallback --fallback
# CPU: 50 файлов на набор, 1 повтор (~8 ч на 63 прогона); WER по ним грубый, сравнения — по GPU.
$EVAL --models $WINDOWED --cpu --cpus $CPUS --limit 50 --fallback --out $OUT/cpu

echo "ALL DONE"
