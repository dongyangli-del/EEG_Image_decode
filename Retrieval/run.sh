#!/usr/bin/env bash
# =============================================================================
# run.sh  –  EEG Retrieval experiment launcher
#
# Usage:
#   bash run.sh                   # run with all defaults (intra-subject ATMS)
#   ENCODER=NICE bash run.sh      # override encoder via environment
#   MODE=loso bash run.sh         # override mode via environment
#   SEEDS="0 1 2 3 4" bash run.sh # one run per seed; average them afterwards
#                                 # with aggregate_seeds.py
#
# All key variables are grouped at the top and can be overridden by setting
# the corresponding environment variable before calling this script, e.g.:
#   MODE=joint ENCODER=Projector EPOCHS=60 bash run.sh
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# ① Data paths  (edit for your environment)
# ---------------------------------------------------------------------------
DATA_PATH="${DATA_PATH:-/vePFS-0x0d/visual/dataset/THINGS_EEG/Preprocessed_data_250Hz}"
IMG_DIR_TRAINING="${IMG_DIR_TRAINING:-/vePFS-0x0d/visual/dataset/THINGS_EEG/images_set/training_images}"
IMG_DIR_TEST="${IMG_DIR_TEST:-/vePFS-0x0d/visual/dataset/THINGS_EEG/images_set/test_images}"

# Directory that contains pre-extracted .pt feature files for ATMS.
# Set to "" to use the features embedded in the EEGDataset instead.
FEATURES_DIR="${FEATURES_DIR:-}"

# ---------------------------------------------------------------------------
# ② Encoder selection
#    Choose from:
#      ATMS | ATM_E | NICE | Projector | MetaEEG
#      EEGNetv4_Encoder | EEGConformer_Encoder | EEGITNet_Encoder
#      ShallowFBCSPNet_Encoder | ATCNet_Encoder
# ---------------------------------------------------------------------------
ENCODER="${ENCODER:-ATMS}"

# Feature type for ATMS external feature loading (only used when FEATURES_DIR is set)
#   ViT-H-14 | UniLIP-2B | UniLIP-3B | InternVL3-2B | EVA01_CLIP_g_14_plus
FEATURE_TYPE="${FEATURE_TYPE:-ViT-H-14}"

# ---------------------------------------------------------------------------
# ③ Training mode
#    intra  – within-subject (one model per subject)
#    loso   – leave-one-subject-out (train on N-1, test on held-out)
#    joint  – joint training on all subjects at once
# ---------------------------------------------------------------------------
MODE="${MODE:-intra}"

# ---------------------------------------------------------------------------
# ④ Subject list (space-separated)
# ---------------------------------------------------------------------------
SUBJECTS="${SUBJECTS:-sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10}"

# ---------------------------------------------------------------------------
# ⑤ Hyperparameters
# ---------------------------------------------------------------------------
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
LR="${LR:-3e-4}"
SEED="${SEED:-42}"
# Several seeds: SEEDS="0 1 2 3 4" (space-separated) repeats the whole run once
# per seed. Each seed then gets its own output and checkpoint folder (see ⑦),
# and aggregate_seeds.py averages the results.
# Unset or empty: one run with SEED, written to the same folders as before.
SEEDS="${SEEDS:-}"
# Early stopping: 0 = disabled
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-10}"
# EMA decay rate: 0 = disabled, typical: 0.999 or 0.9999
EMA_DECAY="${EMA_DECAY:-0.999}"
# Logit scale type: how the learnable temperature parameter is applied
#   exp      – param.exp()    (CLIP-standard, init ≈ 14.29)
#   linear   – param directly (init ≈ 2.66, original code behavior)
#   softplus – softplus(param)(init ≈ 2.73, smooth & always positive)
#   fixed    – param.exp() but frozen (non-learnable, stays at init)
LOGIT_SCALE_TYPE="${LOGIT_SCALE_TYPE:-exp}"
# Average the 4 EEG trials per condition into one signal before training
# true = average (16540 samples/subject), false = keep all trials (66160 samples/subject)
AVG_SIGNAL_TRAINING="${AVG_SIGNAL_TRAINING:-true}"
# Fraction of training data held out as val set (same as Generation/benchmark.sh)
# Use 0 to disable the val split (early stopping will then use test-set loss)
VAL_RATIO="${VAL_RATIO:-0.1}"

# ATMS in loso / joint mode: true = each sample gets the token of its own subject,
# false = all samples of a run share one token
PER_SAMPLE_SUBJECT_IDS="${PER_SAMPLE_SUBJECT_IDS:-false}"
# loso only: probability that a training sample gets the shared token instead
# (the held-out subject is tested with the shared token)
SHARED_TOKEN_PROB="${SHARED_TOKEN_PROB:-0.3}"

# EEG signal shape
N_CHANS="${N_CHANS:-63}"
N_TIMES="${N_TIMES:-250}"

# ---------------------------------------------------------------------------
# ⑥ Hardware
# ---------------------------------------------------------------------------
GPU="${GPU:-cuda:0}"

# ---------------------------------------------------------------------------
# ⑦ Output & logging
# ---------------------------------------------------------------------------
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/retrieval}"
# Root folder of the model checkpoints
CKPT_DIR="${CKPT_DIR:-./models/contrast}"
# With SEEDS set, seed N writes to ${OUTPUT_DIR}/seed<N>/ and ${CKPT_DIR}/seed<N>/,
# so that the runs cannot overwrite each other.
PROJECT="${PROJECT:-eeg_retrieval}"
ENTITY="${ENTITY:-}"
WANDB_LOGGING="${WANDB_LOGGING:-false}"   # set to "true" to enable W&B

# ---------------------------------------------------------------------------
# Seed list
# ---------------------------------------------------------------------------
if [[ -n "${SEEDS//[[:space:]]/}" ]]; then
    PER_SEED_DIRS=true
else
    SEEDS="${SEED}"
    PER_SEED_DIRS=false
fi
set -f                      # no filename expansion while splitting the list
SEED_LIST=(${SEEDS})
set +f
seen_seeds=" "
for seed in "${SEED_LIST[@]}"; do
    if ! [[ "${seed}" =~ ^[0-9]+$ ]]; then
        echo "Error: seed '${seed}' is not a non-negative integer." >&2
        exit 1
    fi
    if [[ "${seen_seeds}" == *" ${seed} "* ]]; then
        echo "Error: seed ${seed} is listed more than once." >&2
        exit 1
    fi
    seen_seeds+="${seed} "
done

# ---------------------------------------------------------------------------
# Print summary
# ---------------------------------------------------------------------------
echo "========================================"
echo "  EEG Retrieval Experiment"
echo "========================================"
echo "  Encoder    : ${ENCODER}"
echo "  Mode       : ${MODE}"
echo "  Feature    : ${FEATURE_TYPE}"
echo "  Features dir: ${FEATURES_DIR:-<dataset>}"
echo "  Subjects   : ${SUBJECTS}"
echo "  Epochs     : ${EPOCHS}"
echo "  Batch size : ${BATCH_SIZE}"
echo "  LR         : ${LR}"
echo "  Seed(s)    : ${SEED_LIST[*]}"
echo "  ES patience: ${EARLY_STOPPING_PATIENCE} (0=off)"
echo "  EMA decay  : ${EMA_DECAY} (0=off)"
echo "  Scale type : ${LOGIT_SCALE_TYPE}"
echo "  Avg trials : ${AVG_SIGNAL_TRAINING}"
echo "  Val ratio  : ${VAL_RATIO} (0=no val split)"
echo "  GPU        : ${GPU}"
if [[ "${PER_SEED_DIRS}" == "true" ]]; then
    echo "  Output dir : ${OUTPUT_DIR}/seed<N>"
    echo "  Ckpt dir   : ${CKPT_DIR}/seed<N>"
else
    echo "  Output dir : ${OUTPUT_DIR}"
    echo "  Ckpt dir   : ${CKPT_DIR}"
fi
echo "========================================"

# ---------------------------------------------------------------------------
# Build the python command (the seed and its folders are added per run below)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

CMD=(
    "${PYTHON}" "${SCRIPT_DIR}/train_unified.py"
    --data_path        "${DATA_PATH}"
    --img_dir_training "${IMG_DIR_TRAINING}"
    --img_dir_test     "${IMG_DIR_TEST}"
    --mode             "${MODE}"
    --encoder_type     "${ENCODER}"
    --feature_type     "${FEATURE_TYPE}"
    --subjects         ${SUBJECTS}
    --epochs           "${EPOCHS}"
    --batch_size       "${BATCH_SIZE}"
    --lr               "${LR}"
    --early_stopping_patience "${EARLY_STOPPING_PATIENCE}"
    --ema_decay               "${EMA_DECAY}"
    --logit_scale_type        "${LOGIT_SCALE_TYPE}"
    --val_ratio               "${VAL_RATIO}"
    --n_chans          "${N_CHANS}"
    --n_times          "${N_TIMES}"
    --gpu              "${GPU}"
    --project          "${PROJECT}"
)

# Optional: external feature directory
if [[ -n "${FEATURES_DIR}" ]]; then
    CMD+=(--features_dir "${FEATURES_DIR}")
fi

# Optional: W&B entity
if [[ -n "${ENTITY}" ]]; then
    CMD+=(--entity "${ENTITY}")
fi

# Optional: W&B logging flag
if [[ "${WANDB_LOGGING}" == "true" ]]; then
    CMD+=(--logger)
fi

# Optional: average trials per condition
if [[ "${AVG_SIGNAL_TRAINING}" == "true" ]]; then
    CMD+=(--avg_trials)
fi

# Optional: per-sample subject tokens
if [[ "${PER_SAMPLE_SUBJECT_IDS}" == "true" ]]; then
    CMD+=(--per_sample_subject_ids --shared_token_prob "${SHARED_TOKEN_PROB}")
fi

# ---------------------------------------------------------------------------
# Execute: one run per seed
# ---------------------------------------------------------------------------
for seed in "${SEED_LIST[@]}"; do
    if [[ "${PER_SEED_DIRS}" == "true" ]]; then
        RUN_OUTPUT_DIR="${OUTPUT_DIR}/seed${seed}"
        RUN_CKPT_DIR="${CKPT_DIR}/seed${seed}"
    else
        RUN_OUTPUT_DIR="${OUTPUT_DIR}"
        RUN_CKPT_DIR="${CKPT_DIR}"
    fi
    RUN_CMD=(
        "${CMD[@]}"
        --seed       "${seed}"
        --output_dir "${RUN_OUTPUT_DIR}"
        --ckpt_dir   "${RUN_CKPT_DIR}"
    )
    echo ""
    echo "Running (seed ${seed}): ${RUN_CMD[*]}"
    echo ""
    "${RUN_CMD[@]}"
done

if [[ "${PER_SEED_DIRS}" == "true" ]]; then
    echo ""
    echo "Finished ${#SEED_LIST[@]} seed(s): ${SEED_LIST[*]}"
    echo "Average them over seeds and subjects with:"
    echo "  ${PYTHON} \"${SCRIPT_DIR}/aggregate_seeds.py\" --results_dir \"${OUTPUT_DIR}\""
fi
