# Общие пути для этапов bench. Относительный BENCH_RUN_DIR отсчитывается от корня репозитория.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
BENCH_RUN_DIR=${BENCH_RUN_DIR:-.work/team-bench}
if [[ "$BENCH_RUN_DIR" != /* ]]; then BENCH_RUN_DIR="$ROOT/$BENCH_RUN_DIR"; fi
DATA="$ROOT/../asr_data"
HF="$ROOT/../whisper-small"
MP="$ROOT/mixed-precision"
M="$BENCH_RUN_DIR/models"
RESULTS="$BENCH_RUN_DIR/results"
X="$BENCH_RUN_DIR/xeon"
PY=(uv run --no-project python)

require_files() {
  local file
  for file in "$@"; do
    if [[ ! -f "$file" ]]; then echo "Missing file: $file" >&2; return 1; fi
  done
}

# Результаты всех стадий одного запуска остаются рядом. mkdir резервирует стадию и для параллельных запусков.
begin_stage() {
  local stage=$1 path
  shift
  for path in "$@"; do
    if [[ -e "$path" || -L "$path" ]]; then
      echo "Output already exists: $path. Select another BENCH_RUN_DIR or move the previous stage." >&2
      return 1
    fi
  done
  LOGS="$BENCH_RUN_DIR/logs/$stage"
  mkdir -p "$BENCH_RUN_DIR/logs" "$RESULTS"
  if ! mkdir "$LOGS"; then
    echo "Stage $stage already started in $BENCH_RUN_DIR. Its logs are in $LOGS." >&2
    return 1
  fi
  echo "Stage log: $LOGS/run.log" >&2
  exec > "$LOGS/run.log" 2>&1
}

# В оценщике один и тот же файл может использоваться с полным окном и с двумя короткими окнами.
model_arguments() {
  local name path
  MODELS=()
  WINDOWED=()
  for name in "$@"; do
    path="$M/$name.bin"
    MODELS+=("$path")
    WINDOWED+=("$path" "$path@mp768" "$path@gptq")
  done
}
