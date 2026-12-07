#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_OUTPUT="outputs_wpvlmedseg_ood"
DEFAULT_SEED=1614
TEST_ONLY=0
MODALITY=""
TARGET_DATASET=""
OUTPUT_DIR="${DEFAULT_OUTPUT}"
SEED="${DEFAULT_SEED}"

MODALITIES=(ultrasound endo derm mri)
ALL_ULTRASOUND=(BUSI BUSBRA BUSUC BUID UDIAT)
ALL_ENDO=(Kvasir ColonDB ClinicDB CVC300 BKAI)
ALL_DERM=(ISIC UWaterlooSkinCancer)
ALL_MRI=(BTMRI BRISC)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_domain_generalization.sh [options]

Default behavior:
  - Run all domain generalization groups: ultrasound, endo, derm, mri
  - Source dataset is fixed as the first dataset of each group
  - Output dir defaults to outputs_wpvlmedseg_ood
  - Seed defaults to 1614

Options:
  --modality <ultrasound|endo|derm|mri>
      Run only one modality group.

  --target-dataset <dataset>
      Only valid when --modality is given.
      Run evaluation only on the specified target dataset within that modality.
      Allowed values by modality:
        ultrasound: BUSI BUSBRA BUSUC BUID UDIAT
        endo:       Kvasir ColonDB ClinicDB CVC300 BKAI
        derm:       ISIC UWaterlooSkinCancer
        mri:        BTMRI BRISC

  --output-dir <path>
      Override output directory. Default: outputs_wpvlmedseg_ood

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

contains_dataset() {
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

run_group() {
  local modality="$1"
  local source
  source="$(get_source_dataset "${modality}")"

  local dataset_str
  dataset_str="$(get_group_datasets "${modality}")"
  read -r -a datasets <<< "${dataset_str}"

  local targets=()
  if [[ -n "${TARGET_DATASET}" ]]; then
    contains_dataset "${TARGET_DATASET}" "${datasets[@]}" || die "Dataset ${TARGET_DATASET} is not in modality ${modality}"
    targets=("${TARGET_DATASET}")
  else
    targets=("${datasets[@]}")
  fi

  local ds
  for ds in "${datasets[@]}"; do
    config_exists "${ds}" || die "Missing config file: configs/${ds}.yaml"
  done

  echo "===================================="
  echo "MODALITY: ${modality}"
  echo "SOURCE DATASET: ${source}"
  echo "TARGET DATASETS: ${targets[*]}"
  echo "OUTPUT DIR: ${OUTPUT_DIR}"
  echo "SEED: ${SEED}"
  echo "TEST ONLY: ${TEST_ONLY}"
  echo "===================================="

  if [[ "${TEST_ONLY}" -eq 0 ]]; then
    python train.py \
      --config-file "configs/${source}.yaml" \
      --output-dir "${OUTPUT_DIR}" \
      --seed "${SEED}"
  fi

  for ds in "${targets[@]}"; do
    echo "Running SOURCE=${source} -> TARGET=${ds}"
    python test.py \
      --config-file "configs/${ds}.yaml" \
      --output-dir "${OUTPUT_DIR}" \
      --source_dataset "${source}" \
      --seed "${SEED}"

    python utils/eval.py \
      --config-file "configs/${ds}.yaml" \
      --output-dir "${OUTPUT_DIR}" \
      --seed "${SEED}"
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

if [[ -n "${TARGET_DATASET}" && -z "${MODALITY}" ]]; then
  die "--target-dataset can only be used together with --modality"
fi

if [[ -n "${MODALITY}" ]]; then
  case "${MODALITY}" in
    ultrasound|endo|derm|mri) ;;
    *) die "Invalid modality: ${MODALITY}. Allowed: ${MODALITIES[*]}" ;;
  esac
  run_group "${MODALITY}"
else
  if [[ -n "${TARGET_DATASET}" ]]; then
    die "--target-dataset requires --modality"
  fi
  for m in "${MODALITIES[@]}"; do
    run_group "${m}"
  done
fi
