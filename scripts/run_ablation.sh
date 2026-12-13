#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="outputs_wpvlmedseg_ablation"
SEED=1614
DATASET_ARG="BUSI"
PERCENTAGE_ARG="25"
VARIANT_ARG="core"
EPOCHS=""
BATCH_SIZE=""
NUM_WORKERS=""
TEST_BATCH_SIZE=""
TEST_SAMPLES=""
DRY_RUN=0
TEST_ONLY=0
TRAIN_ONLY=0
SKIP_EVAL=0
RESUME=0

CORE_VARIANTS=(
  full
  no_pvl_adapter
  baseline_clip
  w_pvl_no_sr
  no_hybrid
  no_aux
  no_text_guidance
  no_local
  no_global
  no_second_pass
  no_mixstyle
  no_clip_loss
)

OPTIONAL_VARIANTS=(
  no_global_attention
  no_d2s
  text_query_adapter
  condseg_lite
)

PREPROC_VARIANTS=(
  preproc_medclipseg_light
  preproc_no_train_aug
  preproc_no_det_preprocess
  preproc_no_sampling_balance
)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_ablation.sh [options]

Default:
  dataset=BUSI, data_percentage=25, variants=core, output_root=outputs_wpvlmedseg_ablation

Options:
  --dataset <name or comma-list>          Example: BUSI or BUSI,BTMRI,Kvasir
  --data-percentage <value or comma-list> Example: 25 or 25,50
  --variants <core|optional|preproc|all|ids>
      Example: core or full,no_aux,no_global or preproc
  --output-root <path>                    Root folder for ablation weights/results
  --seed <int>
  --epochs <int>                          Override TRAIN.NUM_EPOCHS
  --batch-size <int>                      Override TRAIN.BATCH_SIZE
  --num-workers <int>                     Override TRAIN.NUM_WORKERS
  --test-batch-size <int>                 Override TEST.BATCH_SIZE
  --test-samples <int>                    Override TEST.NUM_SAMPLES
  --resume                                Pass --resume to train.py
  --test-only                             Run test.py and eval.py only
  --train-only                            Run train.py only
  --skip-eval                             Skip utils/eval.py
  --dry-run                               Print commands without executing
  -h, --help                              Show this help

Weights are saved under:
  <output-root>/<variant>/<DATASET[_percentage]>/trained_models/seed<seed>/
EOF
}

die() {
  echo "Error: $*" >&2
  exit 2
}

split_csv() {
  local raw="${1// /}"
  [[ -n "$raw" ]] || die "empty comma-separated argument"
  IFS=',' read -r -a SPLIT_OUT <<< "$raw"
}

join_by_comma() {
  local IFS=,
  echo "$*"
}

contains_value() {
  local target="$1"
  shift
  local item
  for item in "$@"; do
    [[ "$item" == "$target" ]] && return 0
  done
  return 1
}

resolve_variants() {
  case "$VARIANT_ARG" in
    core)
      VARIANTS=("${CORE_VARIANTS[@]}")
      ;;
    optional)
      VARIANTS=("${OPTIONAL_VARIANTS[@]}")
      ;;
    preproc)
      VARIANTS=("${PREPROC_VARIANTS[@]}")
      ;;
    all)
      VARIANTS=("${CORE_VARIANTS[@]}" "${OPTIONAL_VARIANTS[@]}" "${PREPROC_VARIANTS[@]}")
      ;;
    *)
      split_csv "$VARIANT_ARG"
      VARIANTS=("${SPLIT_OUT[@]}")
      ;;
  esac
}

set_variant_opts() {
  local variant="$1"
  VARIANT_OPTS=()
  case "$variant" in
    full|no_pvl_adapter|preproc_medclipseg_light|preproc_no_train_aug|preproc_no_det_preprocess|preproc_no_sampling_balance)
      ;;
    baseline_clip)
      VARIANT_OPTS=(MODEL.DECODER.TYPE baseline MODEL.DECODER.RETURN_AUX False TRAIN.AUX_WEIGHT 0.0)
      ;;
    w_pvl_no_sr)
      VARIANT_OPTS=(MODEL.DECODER.TYPE w_pvl MODEL.DECODER.RETURN_AUX False TRAIN.AUX_WEIGHT 0.0)
      ;;
    no_hybrid)
      VARIANT_OPTS=(MODEL.DECODER.HYBRID_FUSE False)
      ;;
    no_aux)
      VARIANT_OPTS=(MODEL.DECODER.RETURN_AUX False TRAIN.AUX_WEIGHT 0.0)
      ;;
    no_text_guidance)
      VARIANT_OPTS=(MODEL.DECODER.TEXT_GUIDANCE False)
      ;;
    no_local)
      VARIANT_OPTS=(MODEL.DECODER.USE_LOCAL False)
      ;;
    no_global)
      VARIANT_OPTS=(MODEL.DECODER.USE_GLOBAL False)
      ;;
    no_global_attention)
      VARIANT_OPTS=(MODEL.DECODER.GLOBAL_ATTENTION False)
      ;;
    no_second_pass)
      VARIANT_OPTS=(MODEL.DECODER.SECOND_PASS False)
      ;;
    no_d2s)
      VARIANT_OPTS=(MODEL.DECODER.USE_D2S_UPSAMPLE False)
      ;;
    no_mixstyle)
      VARIANT_OPTS=(MODEL.DECODER.LOCAL_MIXSTYLE False MODEL.DECODER.LOCAL_MIXSTYLE_P 0.0)
      ;;
    no_clip_loss)
      VARIANT_OPTS=(TRAIN.CLIP_WEIGHT 0.0)
      ;;
    text_query_adapter)
      VARIANT_OPTS=(MODEL.TEXT_QUERY_ADAPTER.ENABLED True)
      ;;
    condseg_lite)
      VARIANT_OPTS=(TRAIN.CONDSEG_LITE.ENABLED True)
      ;;
    *)
      die "unknown variant: $variant"
      ;;
  esac
}

run_or_print() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      [[ $# -ge 2 ]] || die "--dataset requires a value"
      DATASET_ARG="$2"
      shift 2
      ;;
    --data-percentage|--data-percentages)
      [[ $# -ge 2 ]] || die "$1 requires a value"
      PERCENTAGE_ARG="$2"
      shift 2
      ;;
    --variants)
      [[ $# -ge 2 ]] || die "--variants requires a value"
      VARIANT_ARG="$2"
      shift 2
      ;;
    --output-root)
      [[ $# -ge 2 ]] || die "--output-root requires a value"
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed requires a value"
      SEED="$2"
      shift 2
      ;;
    --epochs)
      [[ $# -ge 2 ]] || die "--epochs requires a value"
      EPOCHS="$2"
      shift 2
      ;;
    --batch-size)
      [[ $# -ge 2 ]] || die "--batch-size requires a value"
      BATCH_SIZE="$2"
      shift 2
      ;;
    --num-workers)
      [[ $# -ge 2 ]] || die "--num-workers requires a value"
      NUM_WORKERS="$2"
      shift 2
      ;;
    --test-batch-size)
      [[ $# -ge 2 ]] || die "--test-batch-size requires a value"
      TEST_BATCH_SIZE="$2"
      shift 2
      ;;
    --test-samples)
      [[ $# -ge 2 ]] || die "--test-samples requires a value"
      TEST_SAMPLES="$2"
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --test-only)
      TEST_ONLY=1
      shift
      ;;
    --train-only)
      TRAIN_ONLY=1
      shift
      ;;
    --skip-eval)
      SKIP_EVAL=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ "$TEST_ONLY" -eq 0 || "$TRAIN_ONLY" -eq 0 ]] || die "--test-only and --train-only cannot be used together"

split_csv "$DATASET_ARG"
DATASETS=("${SPLIT_OUT[@]}")
split_csv "$PERCENTAGE_ARG"
PERCENTAGES=("${SPLIT_OUT[@]}")
resolve_variants

COMMON_OPTS=()
[[ -z "$EPOCHS" ]] || COMMON_OPTS+=(TRAIN.NUM_EPOCHS "$EPOCHS")
[[ -z "$BATCH_SIZE" ]] || COMMON_OPTS+=(TRAIN.BATCH_SIZE "$BATCH_SIZE")
[[ -z "$NUM_WORKERS" ]] || COMMON_OPTS+=(TRAIN.NUM_WORKERS "$NUM_WORKERS")
[[ -z "$TEST_BATCH_SIZE" ]] || COMMON_OPTS+=(TEST.BATCH_SIZE "$TEST_BATCH_SIZE")
[[ -z "$TEST_SAMPLES" ]] || COMMON_OPTS+=(TEST.NUM_SAMPLES "$TEST_SAMPLES")

TMP_CONFIG_DIR="configs/_ablation_tmp"
mkdir -p "$TMP_CONFIG_DIR"

echo "Ablation output root: $OUTPUT_ROOT"
echo "Datasets: $(join_by_comma "${DATASETS[@]}")"
echo "Percentages: $(join_by_comma "${PERCENTAGES[@]}")"
echo "Variants: $(join_by_comma "${VARIANTS[@]}")"

for variant in "${VARIANTS[@]}"; do
  set_variant_opts "$variant"
  for dataset in "${DATASETS[@]}"; do
    base_config="configs/${dataset}.yaml"
    [[ -f "$base_config" ]] || die "missing config: $base_config"
    tmp_config="${TMP_CONFIG_DIR}/${dataset}_${variant}.yaml"
    run_or_print "$PYTHON_BIN" utils/make_ablation_config.py \
      --base "$base_config" \
      --output "$tmp_config" \
      --variant "$variant"

    for percentage in "${PERCENTAGES[@]}"; do
      variant_output="${OUTPUT_ROOT}/${variant}"
      opts=("${COMMON_OPTS[@]}" "${VARIANT_OPTS[@]}")
      echo "===================================="
      echo "VARIANT: $variant"
      echo "DATASET: $dataset"
      echo "DATA PERCENTAGE: $percentage"
      echo "OUTPUT DIR: $variant_output"
      echo "SEED: $SEED"
      echo "OPTS: ${opts[*]:-<none>}"
      echo "===================================="

      train_args=()
      [[ "$RESUME" -eq 0 ]] || train_args+=(--resume)
      if [[ "$TEST_ONLY" -eq 0 ]]; then
        run_or_print "$PYTHON_BIN" train.py \
          --config-file "$tmp_config" \
          --output-dir "$variant_output" \
          --data_percentage "$percentage" \
          --seed "$SEED" \
          "${train_args[@]}" \
          "${opts[@]}"
      fi

      if [[ "$TRAIN_ONLY" -eq 0 ]]; then
        run_or_print "$PYTHON_BIN" test.py \
          --config-file "$tmp_config" \
          --output-dir "$variant_output" \
          --source_dataset "$dataset" \
          --data_percentage "$percentage" \
          --seed "$SEED" \
          "${opts[@]}"

        if [[ "$SKIP_EVAL" -eq 0 ]]; then
          run_or_print "$PYTHON_BIN" utils/eval.py \
            --config-file "$tmp_config" \
            --output-dir "$variant_output" \
            --data_percentage "$percentage" \
            --seed "$SEED" \
            "${opts[@]}"
        fi
      fi
    done
  done
done
