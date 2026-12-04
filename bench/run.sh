#!/usr/bin/env bash
# Общий замер методов. Запуск: bash bench/run.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

CPUS=${CPUS:-8,9,10,11}
CQ="$ROOT/whisper.cpp/build/bin/whisper-quantize"   # квантователь calib с патчем imatrix
require_files "$CQ" "$DATA/calib.txt" "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv" "$HF/normalizer.json"
begin_stage run "$M" "$RESULTS/gpu" "$RESULTS/gpu_fallback" "$RESULTS/cpu" "$RESULTS/sha256.txt"
set -x
mkdir "$M"

# 1. Общий рантайм whisper.cpp с патчем mixed-precision. setup_runtime.py скачивает FP16 и сверяет SHA-256.
(cd "$MP" && uv run scripts/setup_runtime.py --backend cuda)
CLI="$MP/.work/whisper.cpp/build-cuda/bin/whisper-cli"
F16="$MP/.work/models/fp16.bin"
ln -s "$F16" "$M/fp16.bin"

# 2. Смешанные карты и равномерные RTN-модели.
LIB="$MP/.work/whisper.cpp/build-cuda/ggml/src/libggml-base.so"
for p in q4_0 q5_0 q8_0 enc_attn enc_ffn dec_self dec_cross dec_ffn encoder m3_enc1; do
  (cd "$MP" && uv run scripts/export_model.py "policies/$p.json" "$M/$p.bin" --library "$LIB")
done
for p in dec_cross_grid dec_cross_cal; do
  (cd "$MP" && uv run --python 3.12 --with numpy==2.3.3 scripts/export_model.py "policies/$p.json" "$M/$p.bin" --library "$LIB")
done

# 3. GPTQ на 16 и 64 записях LibriSpeech train. Окружение и скачанные исходные записи можно использовать повторно.
cd "$ROOT/whisper-quantization"
if [[ ! -x .runtime/venv/bin/python ]]; then
  uv venv --python 3.11 .runtime/venv
  uv pip install --python .runtime/venv/bin/python -r requirements.txt
fi
GQ_PY=(uv run --no-project --python "$PWD/.runtime/venv/bin/python" python)
[[ -f .runtime/data/libri-cal/manifest.jsonl ]] || "${GQ_PY[@]}" fetch_asr.py .runtime/data/libri-cal \
  --split train.100 --offsets 0 3600 7200 10800 14400 18000 21600 25200
"${GQ_PY[@]}" calibrate.py --f16 "$F16" --control "$M/q4_0.bin" \
  --manifest .runtime/data/libri-cal/manifest.jsonl --counts 16 64 --output-dir "$M/gptq"
ln -s "$M/gptq/gptq-q4_0-16.bin" "$M/gptq16.bin"
ln -s "$M/gptq/gptq-q4_0-64.bin" "$M/gptq64.bin"

# 4. Доноры A/B/C для Q4_1 и Q5_1. Статистики C принадлежат именно этому запуску.
cd "$ROOT"
"${PY[@]}" calib/collect_stats.py --model "$HF" --audio-list "$DATA/calib.txt" --out "$M/stats"
"${PY[@]}" calib/npz_to_imatrix.py "$M/stats.npz" "$M/stats.bin"
quantize() {
  local name=$1
  shift
  "$CQ" "$F16" "$M/$name.bin" "$@" > "$LOGS/$name.log" 2>&1
}
quantize A q4_1;    quantize B q4_1 --imatrix-ones;    quantize C q4_1 --imatrix "$M/stats.bin"
quantize A_q5 q5_1; quantize B_q5 q5_1 --imatrix-ones; quantize C_q5 q5_1 --imatrix "$M/stats.bin"
for m in B B_q5; do test "$(grep -c '\[ones\]' "$LOGS/$m.log")" = 193; done
for m in C C_q5; do test "$(grep -c '\[stats\]' "$LOGS/$m.log")" = 192; done

# 5. Все модели одним whisper-cli: GPU и CPU, полный контекст и два варианта короткого окна.
model_arguments fp16 q4_0 q5_0 q8_0 enc_attn enc_ffn dec_self dec_cross dec_ffn encoder m3_enc1 \
  dec_cross_grid dec_cross_cal gptq16 gptq64 A B C A_q5 B_q5 C_q5
sha256sum "${MODELS[@]}" "$M/stats.bin" > "$RESULTS/sha256.txt"
PAIRS=(fp16:q4_0 fp16:q5_0 fp16:q8_0 fp16:gptq16 fp16:gptq64 fp16:m3_enc1 fp16:A fp16:C fp16:A_q5 fp16:C_q5
       q4_0:enc_attn q4_0:enc_ffn q4_0:dec_self q4_0:dec_cross q4_0:dec_ffn q4_0:encoder
       dec_cross:dec_cross_grid dec_cross:dec_cross_cal dec_cross_grid:dec_cross_cal
       q4_0:gptq16 q4_0:gptq64 q4_0:m3_enc1 gptq64:m3_enc1
       A:B B:C A:C A_q5:B_q5 B_q5:C_q5 A_q5:C_q5
       q4_0:A q4_0:C q5_0:A_q5 q5_0:C_q5 m3_enc1:C_q5)
WPAIRS=("${PAIRS[@]}")
for n in fp16 q4_0 q5_0 m3_enc1 gptq64 C C_q5; do
  WPAIRS+=("$n:$n+mp768" "$n:$n+gptq" "$n+mp768:$n+gptq")
done
EVAL=("${PY[@]}" calib/evaluate.py --cli "$CLI" --hf "$HF" --manifests "$DATA/dev_en.tsv" "$DATA/dev_ru.tsv")
"${EVAL[@]}" --models "${MODELS[@]}" --compare "${PAIRS[@]}" --out "$RESULTS/gpu"
"${EVAL[@]}" --models "${WINDOWED[@]}" --compare "${WPAIRS[@]}" --out "$RESULTS/gpu_fallback" --fallback
# CPU: по 50 файлов на набор, один проход.
"${EVAL[@]}" --models "${WINDOWED[@]}" --cpu --cpus "$CPUS" --limit 50 --fallback --out "$RESULTS/cpu"
echo "ALL DONE"
