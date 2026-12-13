#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="outputs_wpvlmedseg_ood"
SEED=1614
PROMPT_SEED=0
DATA_PERCENTAGE=100
MODALITY=""
TARGET_DATASET=""
DATASET_ARG=""
SOURCE_DATASET=""
MODE_ARG="original,no_text,fixed_text,wrong_prompt,synonym_prompt,direction_wrong"
SKIP_GENERATE=0
GENERATE_ONLY=0
SKIP_EVAL=0
DRY_RUN=0
TEST_BATCH_SIZE=""
TEST_SAMPLES=""

MODALITIES=(ultrasound endo derm mri)
ALL_ULTRASOUND=(BUSI BUSBRA BUSUC BUID UDIAT)
ALL_ENDO=(Kvasir ColonDB ClinicDB CVC300 BKAI)
ALL_DERM=(ISIC UWaterlooSkinCancer)
ALL_MRI=(BTMRI BRISC)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_prompt_grounding_stress.sh [options]

Default:
  - Use existing domain-generalization checkpoints in outputs_wpvlmedseg_ood
  - Evaluate all modality groups: ultrasound, endo, derm, mri
  - Source datasets: BUSI, Kvasir, ISIC, BTMRI
  - Prompt variants: original,no_text,fixed_text,wrong_prompt,synonym_prompt,direction_wrong
  - Model seed: 1614; prompt-shuffle seed: 0

Options:
  --modality <ultrasound|endo|derm|mri>
      Run only one modality group.

  --target-dataset <dataset>
      Only valid with --modality. Run only this target dataset in the group.

  --dataset <dataset or comma-list>
      Run direct target dataset(s) instead of modality groups.
      By default each target uses itself as the checkpoint source.
      Useful for in-domain/data-efficiency prompt grounding, including Covid19 and EUS.

  --source-dataset <dataset>
      Only valid with --dataset. Use this checkpoint source for every direct target.

  --output-dir <path>
      Checkpoint/results root. Default: outputs_wpvlmedseg_ood

  --seed <int>
      Model checkpoint seed. Default: 1614

  --prompt-seed <int>
      Seed used only to create wrong_prompt shuffled text. Default: 0

  --modes <comma-list>
      Prompt variants to test. Supported:
        original,no_text,fixed_text,wrong_prompt,synonym_prompt,direction_wrong,direction_drop

  --data-percentage <10|25|50|100>
      Use data-efficiency checkpoint naming. Default: 100.
      For OOD prompt grounding, keep 100.

  --test-batch-size <int>
      Override TEST.BATCH_SIZE.

  --test-samples <int>
      Override TEST.NUM_SAMPLES.

  --skip-generate
      Do not regenerate Test_text_<mode>.xlsx files.

  --generate-only
      Generate prompt files and skip test/eval.

  --skip-eval
      Run test.py but skip utils/eval.py.

  --dry-run
      Print commands without executing them.

  -h, --help
      Show this help.

Examples:
  bash scripts/run_prompt_grounding_stress.sh --modality ultrasound --seed 3407
  bash scripts/run_prompt_grounding_stress.sh --modality endo --target-dataset BKAI --seed 1614
  bash scripts/run_prompt_grounding_stress.sh --dataset BUSI,BTMRI,ISIC,Kvasir,Covid19,EUS --output-dir outputs_wpvlmedseg_efficiency
  bash scripts/run_prompt_grounding_stress.sh --modes original,no_text,wrong_prompt,direction_wrong
EOF
}

die() {
  echo "Error: $*" >&2
  exit 2
}

is_integer() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

split_csv() {
  local raw="${1// /}"
  [[ -n "${raw}" ]] || die "empty comma-separated value"
  IFS=',' read -r -a SPLIT_OUT <<< "${raw}"
}

contains_value() {
  local target="$1"
  shift
  local item
  for item in "$@"; do
    [[ "${item}" == "${target}" ]] && return 0
  done
  return 1
}

config_exists() {
  local dataset="$1"
  [[ -f "configs/${dataset}.yaml" ]]
}

get_group_datasets() {
  local modality="$1"
  case "${modality}" in
    ultrasound) echo "${ALL_ULTRASOUND[*]}" ;;
    endo)       echo "${ALL_ENDO[*]}" ;;
    derm)       echo "${ALL_DERM[*]}" ;;
    mri)        echo "${ALL_MRI[*]}" ;;
    *) return 1 ;;
  esac
}

get_source_dataset() {
  local modality="$1"
  case "${modality}" in
    ultrasound) echo "BUSI" ;;
    endo)       echo "Kvasir" ;;
    derm)       echo "ISIC" ;;
    mri)        echo "BTMRI" ;;
    *) return 1 ;;
  esac
}

run_or_print() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

generate_prompts() {
  local configs=("$@")
  local gen_modes=()
  local mode

  for mode in "${MODES[@]}"; do
    if [[ "${mode}" != "original" ]]; then
      gen_modes+=("${mode}")
    fi
  done

  if [[ "${#gen_modes[@]}" -eq 0 ]]; then
    return 0
  fi

  local mode_csv
  mode_csv="$(IFS=,; echo "${gen_modes[*]}")"

  run_or_print "${PYTHON_BIN}" utils/make_prompt_grounding_stress.py \
    --config-file "${configs[@]}" \
    --modes "${mode_csv}" \
    --seed "${PROMPT_SEED}" \
    --overwrite
}

run_group() {
  local modality="$1"
  local source
  source="$(get_source_dataset "${modality}")"

  local dataset_str
  dataset_str="$(get_group_datasets "${modality}")"
  read -r -a datasets <<< "${dataset_str}"

  local targets=()
  if [[ -n "${TARGET_DATASET}" ]]; then
    contains_value "${TARGET_DATASET}" "${datasets[@]}" || die "Dataset ${TARGET_DATASET} is not in modality ${modality}"
    targets=("${TARGET_DATASET}")
  else
    targets=("${datasets[@]}")
  fi

  local ds
  local configs=()
  for ds in "${targets[@]}"; do
    config_exists "${ds}" || die "Missing config file: configs/${ds}.yaml"
    configs+=("configs/${ds}.yaml")
  done

  echo "===================================="
  echo "PROMPT GROUNDING STRESS TEST"
  echo "MODALITY: ${modality}"
  echo "SOURCE DATASET: ${source}"
  echo "TARGET DATASETS: ${targets[*]}"
  echo "PROMPT MODES: ${MODES[*]}"
  echo "OUTPUT DIR: ${OUTPUT_DIR}"
  echo "MODEL SEED: ${SEED}"
  echo "PROMPT SEED: ${PROMPT_SEED}"
  echo "DATA PERCENTAGE: ${DATA_PERCENTAGE}"
  echo "===================================="

  if [[ "${SKIP_GENERATE}" -eq 0 ]]; then
    generate_prompts "${configs[@]}"
  fi

  if [[ "${GENERATE_ONLY}" -eq 1 ]]; then
    return 0
  fi

  local common_opts=()
  [[ -z "${TEST_BATCH_SIZE}" ]] || common_opts+=(TEST.BATCH_SIZE "${TEST_BATCH_SIZE}")
  [[ -z "${TEST_SAMPLES}" ]] || common_opts+=(TEST.NUM_SAMPLES "${TEST_SAMPLES}")

  for ds in "${targets[@]}"; do
    for mode in "${MODES[@]}"; do
      echo "Running SOURCE=${source} -> TARGET=${ds}, prompt_design=${mode}"
      run_or_print "${PYTHON_BIN}" test.py \
        --config-file "configs/${ds}.yaml" \
        --output-dir "${OUTPUT_DIR}" \
        --source_dataset "${source}" \
        --data_percentage "${DATA_PERCENTAGE}" \
        --prompt_design "${mode}" \
        --seed "${SEED}" \
        "${common_opts[@]}"

      if [[ "${SKIP_EVAL}" -eq 0 ]]; then
        run_or_print "${PYTHON_BIN}" utils/eval.py \
          --config-file "configs/${ds}.yaml" \
          --output-dir "${OUTPUT_DIR}" \
          --data_percentage "${DATA_PERCENTAGE}" \
          --prompt_design "${mode}" \
          --seed "${SEED}" \
          "${common_opts[@]}"
      fi
    done
  done
}

run_direct_datasets() {
  split_csv "${DATASET_ARG}"
  local targets=("${SPLIT_OUT[@]}")
  local ds
  local configs=()

  for ds in "${targets[@]}"; do
    config_exists "${ds}" || die "Missing config file: configs/${ds}.yaml"
    configs+=("configs/${ds}.yaml")
  done

  echo "===================================="
  echo "PROMPT GROUNDING STRESS TEST"
  echo "DIRECT TARGET DATASETS: ${targets[*]}"
  if [[ -n "${SOURCE_DATASET}" ]]; then
    echo "CHECKPOINT SOURCE DATASET: ${SOURCE_DATASET}"
  else
    echo "CHECKPOINT SOURCE DATASET: same as target"
  fi
  echo "PROMPT MODES: ${MODES[*]}"
  echo "OUTPUT DIR: ${OUTPUT_DIR}"
  echo "MODEL SEED: ${SEED}"
  echo "PROMPT SEED: ${PROMPT_SEED}"
  echo "DATA PERCENTAGE: ${DATA_PERCENTAGE}"
  echo "===================================="

  if [[ "${SKIP_GENERATE}" -eq 0 ]]; then
    generate_prompts "${configs[@]}"
  fi

  if [[ "${GENERATE_ONLY}" -eq 1 ]]; then
    return 0
  fi

  local common_opts=()
  [[ -z "${TEST_BATCH_SIZE}" ]] || common_opts+=(TEST.BATCH_SIZE "${TEST_BATCH_SIZE}")
  [[ -z "${TEST_SAMPLES}" ]] || common_opts+=(TEST.NUM_SAMPLES "${TEST_SAMPLES}")

  for ds in "${targets[@]}"; do
    local source="${SOURCE_DATASET:-${ds}}"
    for mode in "${MODES[@]}"; do
      echo "Running SOURCE=${source} -> TARGET=${ds}, prompt_design=${mode}"
      run_or_print "${PYTHON_BIN}" test.py \
        --config-file "configs/${ds}.yaml" \
        --output-dir "${OUTPUT_DIR}" \
        --source_dataset "${source}" \
        --data_percentage "${DATA_PERCENTAGE}" \
        --prompt_design "${mode}" \
        --seed "${SEED}" \
        "${common_opts[@]}"

      if [[ "${SKIP_EVAL}" -eq 0 ]]; then
        run_or_print "${PYTHON_BIN}" utils/eval.py \
          --config-file "configs/${ds}.yaml" \
          --output-dir "${OUTPUT_DIR}" \
          --data_percentage "${DATA_PERCENTAGE}" \
          --prompt_design "${mode}" \
          --seed "${SEED}" \
          "${common_opts[@]}"
      fi
    done
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modality)
      [[ $# -ge 2 ]] || die "--modality requires a value"
      MODALITY="$2"
      shift 2
      ;;
    --target-dataset)
      [[ $# -ge 2 ]] || die "--target-dataset requires a value"
      TARGET_DATASET="$2"
      shift 2
      ;;
    --dataset)
      [[ $# -ge 2 ]] || die "--dataset requires a value"
      DATASET_ARG="$2"
      shift 2
      ;;
    --source-dataset)
      [[ $# -ge 2 ]] || die "--source-dataset requires a value"
      SOURCE_DATASET="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || die "--output-dir requires a value"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed requires a value"
      SEED="$2"
      shift 2
      ;;
    --prompt-seed)
      [[ $# -ge 2 ]] || die "--prompt-seed requires a value"
      PROMPT_SEED="$2"
      shift 2
      ;;
    --modes)
      [[ $# -ge 2 ]] || die "--modes requires a value"
      MODE_ARG="$2"
      shift 2
      ;;
    --data-percentage)
      [[ $# -ge 2 ]] || die "--data-percentage requires a value"
      DATA_PERCENTAGE="$2"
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
    --skip-generate)
      SKIP_GENERATE=1
      shift
      ;;
    --generate-only)
      GENERATE_ONLY=1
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
      die "Unknown argument: $1"
      ;;
  esac
done

is_integer "${SEED}" || die "--seed must be an integer, got: ${SEED}"
is_integer "${PROMPT_SEED}" || die "--prompt-seed must be an integer, got: ${PROMPT_SEED}"
is_integer "${DATA_PERCENTAGE}" || die "--data-percentage must be an integer, got: ${DATA_PERCENTAGE}"
contains_value "${DATA_PERCENTAGE}" 10 25 50 100 || die "--data-percentage must be one of 10,25,50,100"
[[ -z "${TEST_BATCH_SIZE}" ]] || is_integer "${TEST_BATCH_SIZE}" || die "--test-batch-size must be an integer"
[[ -z "${TEST_SAMPLES}" ]] || is_integer "${TEST_SAMPLES}" || die "--test-samples must be an integer"
[[ -n "${OUTPUT_DIR}" ]] || die "--output-dir cannot be empty"

split_csv "${MODE_ARG}"
MODES=("${SPLIT_OUT[@]}")
for mode in "${MODES[@]}"; do
  contains_value "${mode}" original no_text fixed_text wrong_prompt synonym_prompt direction_wrong direction_drop \
    || die "Unsupported prompt mode: ${mode}"
done

[[ "${SKIP_GENERATE}" -eq 0 || "${GENERATE_ONLY}" -eq 0 ]] || die "--skip-generate and --generate-only cannot be used together"
if [[ -n "${TARGET_DATASET}" && -z "${MODALITY}" ]]; then
  die "--target-dataset can only be used together with --modality"
fi
if [[ -n "${DATASET_ARG}" && -n "${MODALITY}" ]]; then
  die "--dataset cannot be used together with --modality"
fi
if [[ -n "${DATASET_ARG}" && -n "${TARGET_DATASET}" ]]; then
  die "--dataset cannot be used together with --target-dataset"
fi
if [[ -n "${SOURCE_DATASET}" && -z "${DATASET_ARG}" ]]; then
  die "--source-dataset can only be used together with --dataset"
fi

if [[ -n "${DATASET_ARG}" ]]; then
  run_direct_datasets
elif [[ -n "${MODALITY}" ]]; then
  contains_value "${MODALITY}" "${MODALITIES[@]}" || die "Invalid modality: ${MODALITY}. Allowed: ${MODALITIES[*]}"
  run_group "${MODALITY}"
else
  for m in "${MODALITIES[@]}"; do
    run_group "${m}"
  done
fi
