"""Where the pretrained models are loaded from.

All scripts in Generation/ and Retrieval/ should import from here instead
of hard-coding HuggingFace model IDs or absolute paths.

By default the diffusion models are downloaded from the Hugging Face Hub
(and cached in ~/.cache/huggingface). To use local copies instead, set
PRETRAINED_ROOT to a folder that holds them under the names below, e.g.

    PRETRAINED_ROOT=/mnt/fast_ssd/pretrained python train.py
"""

import os

# Folder of local model copies; None means: download from the Hugging Face Hub
PRETRAINED_ROOT = os.environ.get('PRETRAINED_ROOT') or None


def _p(*parts):
    return os.path.join(PRETRAINED_ROOT or './pretrained', *parts)


def _model(hf_id, local_name):
    """Hugging Face repo id, or <PRETRAINED_ROOT>/<local_name> when PRETRAINED_ROOT is set."""
    return _p(local_name) if PRETRAINED_ROOT else hf_id


def is_local(path):
    """True for a local model folder; pass it as local_files_only so that
    local copies never trigger a download and Hub ids can be downloaded."""
    return os.path.isdir(path)


# ── Diffusion models ──────────────────────────────────────────────────────────
SDXL_TURBO_DIR      = _model('stabilityai/sdxl-turbo', 'sdxl-turbo')
SDXL_BASE_DIR       = _model('stabilityai/stable-diffusion-xl-base-1.0', 'stable-diffusion-xl-base-1.0')

# ── IP-Adapter ────────────────────────────────────────────────────────────────
IP_ADAPTER_DIR      = _model('h94/IP-Adapter', 'ip-adapter')   # subfolder sdxl_models/

# ── Vision encoders (local only; not used by the current scripts) ─────────────
EVA_CLIP_DIR        = _p('EVA-CLIP')
INTERN_VIT_DIR      = _p('InternViT-6B-448px-V1-5')
SIGLIP2_DIR         = _p('siglip2-giant-opt-patch16-256')
PE_CORE_DIR         = _p('PE-Core-G14-448')
DFN_DIR             = _p('DFN-public')
DINOV2_DIR          = _p('dinov2')

# ── Misc ──────────────────────────────────────────────────────────────────────
PRIORS_DIR          = _p('priors')
