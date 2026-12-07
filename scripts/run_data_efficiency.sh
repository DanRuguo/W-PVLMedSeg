#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_OUTPUT="outputs_wpvlmedseg_efficiency"
DEFAULT_SEED=1614
DEFAULT_PERCENTAGES=(10 25 50 100)
ALL_DATASETS=(BUSI BTMRI ISIC Kvasir Covid19 EUS)

DATASET=""
OUTPUT_DIR="${DEFAULT_OUTPUT}"
SEED="${DEFAULT_SEED}"
TEST_ONLY=0
PERCENTAGE_ARG="10,25,50,100"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_data_efficiency.sh [options]

Default behavior:
  - Run all data-efficiency datasets: BUSI BTMRI ISIC Kvasir Covid19 EUS
  - For each dataset, run 10, 25, 50, 100 percent training/testing/evaluation
  - Output dir defaults to outputs_wpvlmedseg_efficiency
  - Seed defaults to 1614

Options:
  --dataset <BUSI|BTMRI|ISIC|Kvasir|Covid19|EUS>
      Run only one dataset.

  --data-percentage <value or comma-separated list>
  --data-percentages <value or comma-separated list>
      Allowed values: 10,25,50,100
      Examples:
        --data-percentage 25
        --data-percentages 10,25,50

  --output-dir <path>
      Override output directory. Default: outputs_wpvlmedseg_efficiency

  --seed <int>
      Override random seed. Default: 1614

  --test-only
      Skip training and run only test.py + utils/eval.py.

  -h, --help
      Show this help.
EOF
}

die() {
  echo "Error: $*" >&2
  exit 2
}

is_integer() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

contains_value() {
  local target="$1"
  shift
  local item
  for item in "$@"; do
    if [[ "${item}" == "${target}" ]]; then
      return 0
    fi
  done
  return 1
}

config_exists() {
  local dataset="$1"
  [[ -f "configs/${dataset}.yaml" ]]
}

normalize_percentages() {
  local raw="$1"
  local cleaned="${raw// /}"
  [[ -n "${cleaned}" ]] || die "Data percentage list cannot be empty"

  IFS=',' read -r -a parsed <<< "${cleaned}"
  [[ "${#parsed[@]}" -gt 0 ]] || die "Failed to parse data percentages: ${raw}"

  local validated=()
  local p
  for p in "${parsed[@]}"; do
    is_integer "${p}" || die "Invalid data percentage: ${p}"
    contains_value "${p}" 10 25 50 100 || die "Unsupported data percentage: ${p}. Allowed: 10,25,50,100"
    if ! contains_value "${p}" "${validated[@]}"; then
      validated+=("${p}")
    fi
  done

  echo "${validated[*]}"
}

run_one() {
  local dataset="$1"
  local percentage="$2"

  config_exists "${dataset}" || die "Missing config file: configs/${dataset}.yaml"

  echo "===================================="
  echo "DATASET: ${dataset}"
  echo "DATA PERCENTAGE: ${percentage}"
  echo "OUTPUT DIR: ${OUTPUT_DIR}"
  echo "SEED: ${SEED}"
  echo "TEST ONLY: ${TEST_ONLY}"
  echo "===================================="

  if [[ "${TEST_ONLY}" -eq 0 ]]; then
    python train.py \
      --config-file "configs/${dataset}.yaml" \
      --output-dir "${OUTPUT_DIR}" \
      --data_percentage "${percentage}" \
      --seed "${SEED}"
  fi

  python test.py \
    --config-file "configs/${dataset}.yaml" \
    --output-dir "${OUTPUT_DIR}" \
    --source_dataset "${dataset}" \
    --data_percentage "${percentage}" \
    --seed "${SEED}"

  python utils/eval.py \
    --config-file "configs/${dataset}.yaml" \
    --output-dir "${OUTPUT_DIR}" \
    --data_percentage "${percentage}" \
    --seed "${SEED}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      [[ $# -ge 2 ]] || die "--dataset requires a value"
      DATASET="$2"
      shift 2
      ;;
    --data-percentage|--data-percentages)
      [[ $# -ge 2 ]] || die "$1 requires a value"
      PERCENTAGE_ARG="$2"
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
    --test-only)
      TEST_ONLY=1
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
[[ -n "${OUTPUT_DIR}" ]] || die "--output-dir cannot be empty"

read -r -a PERCENTAGES <<< "$(normalize_percentages "${PERCENTAGE_ARG}")"

DATASETS=()
if [[ -n "${DATASET}" ]]; then
  contains_value "${DATASET}" "${ALL_DATASETS[@]}" || die "Invalid dataset: ${DATASET}. Allowed: ${ALL_DATASETS[*]}"
  DATASETS=("${DATASET}")
else
  DATASETS=("${ALL_DATASETS[@]}")
fi

for ds in "${DATASETS[@]}"; do
  for p in "${PERCENTAGES[@]}"; do
    run_one "${ds}" "${p}"
  done
done
