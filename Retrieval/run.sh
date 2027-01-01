#!/usr/bin/env bash
# =============================================================================
# run.sh  –  EEG Retrieval experiment launcher
#
# Usage:
#   bash run.sh                   # run with all defaults (intra-subject ATMS)
#   ENCODER=NICE bash run.sh      # override encoder via environment
#   MODE=loso bash run.sh         # override mode via environment
#
# Default evaluation protocol: the model is selected on a validation set and the
# test results are averaged over three seeds. With no variable set, this script
# trains with the seeds 0 1 2 and then prints the average (aggregate_seeds.py).
# A run that departs from this (one seed, no validation set, ...) says so in a
# notice at the start and above the summary table.
#   SEEDS="42" bash run.sh        # a single seed has to be asked for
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

# Directory of the CLIP features that the dataset loads when FEATURES_DIR is
# empty: ViT-H-14_features_train.pt and ViT-H-14_features_test.pt. A file that
# is missing there is computed with CLIP (the CLIP model is downloaded for this)
# and saved there. Set to "" for the default, features/ at the repository root.
CLIP_FEATURES_DIR="${CLIP_FEATURES_DIR:-}"

# Dataset: things-eeg2 | things-meg. Sets the subjects and the shape of the signal
DATASET="${DATASET:-things-eeg2}"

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
if [[ "${DATASET}" == "things-meg" ]]; then
    SUBJECTS="${SUBJECTS:-sub-01 sub-02 sub-03 sub-04}"
else
    SUBJECTS="${SUBJECTS:-sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10}"
fi

# ---------------------------------------------------------------------------
# ⑤ Hyperparameters
# ---------------------------------------------------------------------------
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
LR="${LR:-3e-4}"
# Seeds, space-separated. The whole run is repeated once per seed, each seed with
# its own output and checkpoint folder (see ⑦); aggregate_seeds.py then averages
# the test results over the seeds.
#   default        three seeds, "0 1 2" (the default evaluation protocol)
#   SEEDS="42"     a single seed; any other list works the same way
#   SEED=42        the variable of earlier versions, kept as a short form of
#                  SEEDS="42"; ignored when SEEDS is set
SEED="${SEED:-}"
SEEDS="${SEEDS:-${SEED:-0 1 2}}"
# Early stopping: stop when the validation loss has not improved for this many
# epochs; the checkpoint with the lowest validation loss is the one that is tested.
# 0 = disabled: the last epoch is tested (not the default evaluation protocol)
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
# Use 0 to disable the val split: early stopping and model selection then use the
# test-set loss (not the default evaluation protocol)
VAL_RATIO="${VAL_RATIO:-0.1}"

# ATMS in loso / joint mode: true = each sample gets the token of its own subject,
# false = all samples of a run share one token
PER_SAMPLE_SUBJECT_IDS="${PER_SAMPLE_SUBJECT_IDS:-false}"
# loso only: probability that a training sample gets the shared token instead
# (the held-out subject is tested with the shared token)
SHARED_TOKEN_PROB="${SHARED_TOKEN_PROB:-0.3}"

# Signal shape: channels and samples of 0-1 s
if [[ "${DATASET}" == "things-meg" ]]; then
    N_CHANS="${N_CHANS:-271}"
    N_TIMES="${N_TIMES:-200}"
else
    N_CHANS="${N_CHANS:-63}"
    N_TIMES="${N_TIMES:-250}"
fi

# ---------------------------------------------------------------------------
# ⑥ Hardware
# ---------------------------------------------------------------------------
GPU="${GPU:-cuda:0}"

# ---------------------------------------------------------------------------
# ⑦ Output & logging
# ---------------------------------------------------------------------------
# THINGS-MEG gets its own folders, so that the averages never mix two datasets
if [[ "${DATASET}" == "things-eeg2" ]]; then SUFFIX=""; else SUFFIX="_${DATASET}"; fi
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/retrieval${SUFFIX}}"
# Root folder of the model checkpoints
CKPT_DIR="${CKPT_DIR:-./models/contrast${SUFFIX}}"
# Seed N writes to ${OUTPUT_DIR}/seed<N>/ and ${CKPT_DIR}/seed<N>/. Below that,
# every run has its own folder, <mode>/<encoder>/<subject>/<run id>/ for the
# results, which no other run can write to (see claim_run_id in
# retrieval_engine.py). The averages over the seeds are written to
# ${OUTPUT_DIR}/ itself.
PROJECT="${PROJECT:-eeg_retrieval}"
ENTITY="${ENTITY:-}"
WANDB_LOGGING="${WANDB_LOGGING:-false}"   # set to "true" to enable W&B

# ---------------------------------------------------------------------------
# Seed list
# ---------------------------------------------------------------------------
PROTOCOL_N_SEEDS=3          # number of seeds of the default evaluation protocol
set -f                      # no filename expansion while splitting the list
SEED_LIST=(${SEEDS})
set +f
if [[ ${#SEED_LIST[@]} -eq 0 ]]; then
    echo "Error: SEEDS is empty." >&2
    exit 1
fi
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
echo "  Dataset    : ${DATASET}"
echo "  Encoder    : ${ENCODER}"
echo "  Mode       : ${MODE}"
echo "  Feature    : ${FEATURE_TYPE}"
echo "  Features dir: ${FEATURES_DIR:-<dataset>}"
echo "  CLIP feat dir: ${CLIP_FEATURES_DIR:-<repository>/features}"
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
echo "  Output dir : ${OUTPUT_DIR}/seed<N>/${MODE}/${ENCODER}"
echo "  Ckpt dir   : ${CKPT_DIR}/seed<N>"
echo "========================================"

# ---------------------------------------------------------------------------
# Notice when this call departs from the default evaluation protocol
# (model selected on the validation set, average over three seeds).
# aggregate_seeds.py repeats it above the summary table, from the result files.
# ---------------------------------------------------------------------------
is_zero_or_less() { awk -v v="$1" 'BEGIN { exit !(v + 0 <= 0) }'; }

PROTOCOL_NOTES=()
if is_zero_or_less "${VAL_RATIO}"; then
    PROTOCOL_NOTES+=("VAL_RATIO=${VAL_RATIO}: no validation set, the model is selected on the test loss")
fi
if is_zero_or_less "${EARLY_STOPPING_PATIENCE}"; then
    PROTOCOL_NOTES+=("EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE}: no model selection, the last epoch is tested")
fi
if [[ ${#SEED_LIST[@]} -ne ${PROTOCOL_N_SEEDS} ]]; then
    PROTOCOL_NOTES+=("${#SEED_LIST[@]} seed(s) (${SEED_LIST[*]}) instead of ${PROTOCOL_N_SEEDS}")
fi
if [[ ${#PROTOCOL_NOTES[@]} -gt 0 ]]; then
    echo ""
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "  NOT THE DEFAULT EVALUATION PROTOCOL"
    echo "  (default: model selected on the validation set, average over ${PROTOCOL_N_SEEDS} seeds)"
    for note in "${PROTOCOL_NOTES[@]}"; do
        echo "    - ${note}"
    done
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
fi

# ---------------------------------------------------------------------------
# Build the python command (the seed and its folders are added per run below)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

CMD=(
    "${PYTHON}" "${SCRIPT_DIR}/train_unified.py"
    --dataset          "${DATASET}"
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

# Optional: directory of the CLIP features
if [[ -n "${CLIP_FEATURES_DIR}" ]]; then
    CMD+=(--clip_features_dir "${CLIP_FEATURES_DIR}")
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
    RUN_CMD=(
        "${CMD[@]}"
        --seed       "${seed}"
        --output_dir "${OUTPUT_DIR}/seed${seed}"
        --ckpt_dir   "${CKPT_DIR}/seed${seed}"
    )
    echo ""
    echo "Running (seed ${seed}): ${RUN_CMD[*]}"
    echo ""
    "${RUN_CMD[@]}"
done

# ---------------------------------------------------------------------------
# Average over the seeds of this call
#
# Each subject is averaged over its seeds, then mean and standard deviation
# across subjects are reported. The tables cover every encoder and mode that has
# results for these seeds in ${OUTPUT_DIR}, so after several calls of this script
# (other ENCODER or MODE) the last one prints the complete table.
# ---------------------------------------------------------------------------
echo ""
echo "Finished ${#SEED_LIST[@]} seed(s): ${SEED_LIST[*]}"
echo ""
"${PYTHON}" "${SCRIPT_DIR}/aggregate_seeds.py" \
    --results_dir "${OUTPUT_DIR}" \
    --seeds "${SEED_LIST[@]}"
