# Запускает generate.py + evaluate.py для всех моделей на всех датасетах.
#
# Использование:
#   bash scripts/run_all.sh
#   bash scripts/run_all.sh --limit 100          # ограничить число примеров
#   bash scripts/run_all.sh --results-dir /data/results
#   bash scripts/run_all.sh --skip-existing       # пропустить уже готовые JSON
#   bash scripts/run_all.sh --p-true-batch-size 4 # микробатч для P_true в evaluate.py
#   bash scripts/run_all.sh --generation-backend transformers
#
# Результаты сохраняются в:
#   <results_dir>/<model>/<dataset>/generations.json
#   <results_dir>/<model>/<dataset>/metrics.md

set -euo pipefail

export HF_HOME="/workspace/.cache/huggingface"

# ── конфигурация ────────────────────────────────────────────────────────────
MODELS=(
    # Qwen Math
    # qwen2_5_math_1_5b
    qwen2_5_math_1_5b_4bit
    # qwen2_5_math_7b
    # qwen2_5_math_7b_4bit

    # # Qwen Instruct
    # qwen2_5_1_5b_instruct
    # qwen2_5_7b_instruct

    # # Mistral Math
    # mathstral_7b_v0_1

    # # Llemma
    # llemma_7b

    # # 8bit
    # qwen2_5_math_1_5b_8bit
    # qwen2_5_math_7b_8bit
)

DATASETS=(
    # English datasets
    # gsm8k
    # math500
    omnimath
    # putnam_axiom_v1
    # putnam_axiom_v2

    # # Russian datasets
    # ru_gsm8k
    # ru_math500
    # ru_omnimath
    # ru_putnam_axiom_v1
    # ru_putnam_axiom_v2
)

RESULTS_DIR="results"
LIMIT_ARGS=""
P_TRUE_BATCH_ARGS=""
GENERATION_BACKEND_ARGS=""
SKIP_EXISTING=0

# ── разбор аргументов ────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --limit)
            LIMIT_ARGS="--limit $2"
            shift 2
            ;;
        --results-dir)
            RESULTS_DIR="$2"
            shift 2
            ;;
        --skip-existing)
            SKIP_EXISTING=1
            shift
            ;;
        --p-true-batch-size)
            P_TRUE_BATCH_ARGS="--p-true-batch-size $2"
            shift 2
            ;;
        --generation-backend)
            case "$2" in
                auto|vllm|transformers)
                    GENERATION_BACKEND_ARGS="--generation-backend $2"
                    shift 2
                    ;;
                *)
                    echo "Некорректный backend генерации: $2" >&2
                    echo "Допустимые значения: auto, vllm, transformers" >&2
                    exit 1
                    ;;
            esac
            ;;
        *)
            echo "Неизвестный аргумент: $1" >&2
            echo "Использование: $0 [--limit N] [--results-dir DIR] [--skip-existing] [--p-true-batch-size N] [--generation-backend auto|vllm|transformers]" >&2
            exit 1
            ;;
    esac
done

# ── вспомогательные функции ──────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*"; }
log_err() { echo "[$(date '+%H:%M:%S')] ERROR: $*" >&2; }

elapsed_fmt() {
    local secs=$1
    printf "%02d:%02d:%02d" $((secs/3600)) $(((secs%3600)/60)) $((secs%60))
}

# ── основной цикл ────────────────────────────────────────────────────────────
TOTAL_START=$SECONDS
TOTAL=$(( ${#MODELS[@]} * ${#DATASETS[@]} ))
DONE=0
FAILED=0
SKIPPED=0

log "Начало: ${#MODELS[@]} моделей * ${#DATASETS[@]} датасетов = ${TOTAL} комбинаций"
log "Результаты: ${RESULTS_DIR}/"
[[ -n "$LIMIT_ARGS" ]] && log "Лимит примеров: ${LIMIT_ARGS}"
[[ -n "$P_TRUE_BATCH_ARGS" ]] && log "Параметр P_true: ${P_TRUE_BATCH_ARGS}"
[[ -n "$GENERATION_BACKEND_ARGS" ]] && log "Backend генерации: ${GENERATION_BACKEND_ARGS}"
echo

for MODEL in "${MODELS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do

        OUT_DIR="${RESULTS_DIR}/${MODEL}/${DATASET}"
        GEN_FILE="${OUT_DIR}/generations.json"
        GEN_LOG="${OUT_DIR}/generations.log"   # пишется самим generate.py
        METRICS_FILE="${OUT_DIR}/metrics.md"
        LOG_EVAL="${OUT_DIR}/evaluate.log"

        DONE=$(( DONE + 1 ))
        log "[${DONE}/${TOTAL}] model=${MODEL}  dataset=${DATASET}"

        mkdir -p "${OUT_DIR}"

        # ── генерация ───────────────────────────────────────────────────────
        if [[ $SKIP_EXISTING -eq 1 && -f "$GEN_FILE" ]]; then
            log "  SKIP генерация (файл уже существует: ${GEN_FILE})"
            SKIPPED=$(( SKIPPED + 1 ))
        else
            log "  Генерация -> ${GEN_FILE}"
            GEN_START=$SECONDS

            if [[ $DATASET == "ru_alpaca" ]]; then
                PROMPT_CONFIG="ru_alpaca"
            elif [[ $DATASET == ru_* ]]; then
                PROMPT_CONFIG="ru_qwen_math"
            else
                PROMPT_CONFIG="qwen_math"  # дефолтный шаблон
            fi


            if python3 generate.py \
                    --dataset "${DATASET}" \
                    --model-config "${MODEL}" \
                    --prompt-config "${PROMPT_CONFIG}" \
                    --output "${GEN_FILE}" \
                    ${GENERATION_BACKEND_ARGS} \
                    ${LIMIT_ARGS}; then
                log "  Генерация завершена за $(elapsed_fmt $(( SECONDS - GEN_START )))"
            else
                log_err "  Генерация FAILED (model=${MODEL}, dataset=${DATASET})"
                log_err "  Лог: ${GEN_LOG}"
                FAILED=$(( FAILED + 1 ))
                continue
            fi
        fi

        # ── оценка ──────────────────────────────────────────────────────────
        log "  Оценка -> ${METRICS_FILE}"
        EVAL_START=$SECONDS

        if [[ $DATASET == ru_* ]]; then
            BERTSCORE_LANG="ru"
        else
            BERTSCORE_LANG="en"
        fi

        if python3 evaluate.py \
                --generations "${GEN_FILE}" \
                --model-config "${MODEL}" \
                --output "${METRICS_FILE}" \
                --quality-metric f1 \
                --bertscore-lang "${BERTSCORE_LANG}" \
                ${P_TRUE_BATCH_ARGS} \
                2>&1 | tee "${LOG_EVAL}"; then
            log "  Оценка завершена за $(elapsed_fmt $(( SECONDS - EVAL_START )))"
            log "  Таблица метрик: ${METRICS_FILE}"
        else
            log_err "  Оценка FAILED (model=${MODEL}, dataset=${DATASET})"
            log_err "  Лог: ${LOG_EVAL}"
            FAILED=$(( FAILED + 1 ))
            continue
        fi

        echo
    done
done

# ── итоги ────────────────────────────────────────────────────────────────────
TOTAL_TIME=$(elapsed_fmt $(( SECONDS - TOTAL_START )))
echo "══════════════════════════════════════════"
log "Готово. Общее время: ${TOTAL_TIME}"
log "Комбинаций: ${TOTAL} | Пропущено: ${SKIPPED} | Ошибок: ${FAILED}"
echo "══════════════════════════════════════════"

[[ $FAILED -gt 0 ]] && exit 1 || exit 0
