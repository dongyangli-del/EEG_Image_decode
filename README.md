<div align="center">

<h1>Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion</h1>

<p>
  <b><a href="https://dongyangli-del.github.io/">Dongyang Li</a> · <a href="https://hedges0-0.github.io/">Chen Wei</a> · <a href="https://github.com/1275673085/">Shiying Li</a> · <a href="https://phyever.github.io/">Jiachen Zou</a> · <a href="https://faculty.sustech.edu.cn/liuqy/en/">Quanying Liu</a></b><br>
  Southern University of Science and Technology
</p>

[![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-0b5fff?style=for-the-badge)](https://proceedings.neurips.cc/paper_files/paper/2024/file/ba5f1233efa77787ff9ec015877dbd1f-Paper-Conference.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2403.07721-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.07721)
[![Dataset](https://img.shields.io/badge/Dataset-ff7a00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/LidongYang/EEG_Image_decode)
[![braindecode](https://img.shields.io/badge/braindecode-ATMS-2ea44f?style=for-the-badge&logo=python&logoColor=white)](#-use-atm-s-from-braindecode)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-555555?style=for-the-badge)](LICENSE)

[![Follow-up: BHA, ICLR 2027](https://img.shields.io/badge/Follow--up-BHA_%C2%B7_ICLR_2027-8250df?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ncclab-sustech/BHA)

<img src="imgs/fig-framework.png" alt="Framework" style="max-width: 100%; height: auto;"/>
Framework of our proposed method.

<!--  -->
<img src="imgs/fig-genexample.png" alt="fig-genexample" style="max-width: 90%; height: auto;"/>  

Some examples of using EEG to reconstruct stimulus images.


</div>

---

## 📰 News

- **2026-12-19** · 🔥 Check out our follow-up work **[BHA](https://github.com/ncclab-sustech/BHA)** (*Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding*, **ICLR 2027**). One brain encoder distils four vision teachers and decodes images from EEG, MEG, fMRI and MUA. [Paper](https://arxiv.org/abs/2611.36444) · [Project page](https://ncclab-sustech.github.io/BHA-project-page/) · [Demo](https://huggingface.co/spaces/LidongYang/BHA) · [Code](https://github.com/ncclab-sustech/BHA)
- **2026-12-19** · 🚀 The refactored code (formerly the `develop` branch) is now on `main`. The original NeurIPS 2024 scripts and notebooks are kept under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024).
- **2026-12-16** · 🧩 ATM-S is available in [braindecode](https://braindecode.org) as `braindecode.models.ATMS`; see [Use ATM-S from braindecode](#-use-atm-s-from-braindecode).
- **2024-09-26** · 🎉 Accepted to **NeurIPS 2024**.

---

## 🚀 Quick Start

### ⚙️ Environment

```bash
. setup.sh && conda activate BCI
```

### 📦 Data

Download the preprocessed data from [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode). It contains:

- `Preprocessed_data_250Hz/sub-01 … sub-10`: preprocessed THINGS-EEG2; `preprocessed_MEG/`: preprocessed THINGS-MEG; `images_set.tar.gz`: stimulus images (`training_images/`, `test_images/`).
- `ViT-H-14_features_{train,test}.pt`: CLIP image features; `{train,test}_image_latent_512.pt`: SDXL-VAE latents of the images.
- `emb_eeg/ATM_S_eeg_features_sub-XX_{train,test}.pt`: EEG embeddings of the trained ATM-S encoder; `fintune_ckpts/sub-XX/diffusion_prior.pt`: the diffusion prior of each subject.

The trained encoder weights are not released. The scripts read the data location from environment variables; set them before running:

```bash
export DATA_PATH=/path/to/Preprocessed_data_250Hz
export IMG_DIR_TRAINING=/path/to/images_set/training_images
export IMG_DIR_TEST=/path/to/images_set/test_images
```

SDXL-Turbo, SDXL-base and IP-Adapter are downloaded from the Hugging Face Hub on first use (`stabilityai/sdxl-turbo`, `stabilityai/stable-diffusion-xl-base-1.0`, `h94/IP-Adapter`). To use local copies instead, e.g. on a machine without internet, set `PRETRAINED_ROOT` to a folder holding `sdxl-turbo/`, `stable-diffusion-xl-base-1.0/` and `ip-adapter/` (see `pretrained_paths.py`).

Raw data: THINGS-EEG2 on [OSF](https://osf.io/3jk45/), THINGS-MEG on [OpenNeuro ds004212](https://openneuro.org/datasets/ds004212/versions/2.0.0). To preprocess them yourself:

```bash
python EEG-preprocessing/preprocessing.py --sub 1 --project_dir /path/to/Things-EEG2/
python MEG-preprocessing/preprocess_meg.py --help
```

---

## 🔍 Task 1 — Image Retrieval

Entry point: **`Retrieval/run.sh`**

Train an ATMS encoder with CLIP contrastive loss for zero-shot 200-way image retrieval.

```bash
cd Retrieval/
bash run.sh
```

With no variable set, this follows the default [evaluation protocol](#-evaluation-protocol): it trains with three seeds, selects the model of each run on a validation set, and prints the test results averaged over the seeds.

All configurations are controlled by environment variables at the top of the script:

| Variable     | Default            | Description                                                                     |
|:-------------|:-------------------|:--------------------------------------------------------------------------------|
| `ENCODER`    | `ATMS`             | Encoder architecture (`ATMS` / `EEGNetv4_Encoder` / `EEGConformer_Encoder` / …) |
| `MODE`       | `intra`            | Training mode: `intra` (within-subject) / `loso` (leave-one-out) / `joint`      |
| `SUBJECTS`   | `sub-01 … sub-10`  | Space-separated subject list                                                    |
| `EPOCHS`     | `500`              | Training epochs                                                                 |
| `BATCH_SIZE` | `1024`             | Batch size                                                                      |
| `SEEDS`      | `0 1 2`            | Space-separated seeds: one complete run per seed, each in its own `seed<N>/` folder. A single seed has to be asked for, e.g. `SEEDS="42"` |
| `SEED`       | —                  | Variable of earlier versions, kept as a short form: `SEED=42` is the same as `SEEDS="42"`. Ignored when `SEEDS` is set |
| `VAL_RATIO`  | `0.1`              | Share of the training set held out as the validation set. `0`: no validation set |
| `EARLY_STOPPING_PATIENCE` | `10`  | Training stops when the validation loss has not improved for this many epochs. `0`: off, the last epoch is tested |
| `DATA_PATH`  | —                  | Path to preprocessed EEG data                                                   |
| `CLIP_FEATURES_DIR` | —           | Folder of the CLIP image and text features, `ViT-H-14_features_train.pt` and `ViT-H-14_features_test.pt`. A file that is missing there is computed with CLIP and saved there. Not set: `features/` at the repository root |
| `PER_SAMPLE_SUBJECT_IDS` | `false` | ATMS in `loso` / `joint` mode: give each sample the token of its own subject (see below) |
| `SHARED_TOKEN_PROB` | `0.3`       | `loso` with the option above: share of training samples that get the shared token |

Override any variable inline:

```bash
ENCODER=EEGNetv4_Encoder MODE=loso EPOCHS=100 bash run.sh
```

**Subject tokens (ATMS).** By default, all samples of a run get the same subject token. With `PER_SAMPLE_SUBJECT_IDS=true`:

- `joint`: each sample gets the token (and the input layer) of the subject it was recorded from, in training and test.
- `loso`: each training sample gets the token of its subject, or the shared token with probability `SHARED_TOKEN_PROB`. The held-out subject is tested with the shared token, and early stopping uses it too.

```bash
PER_SAMPLE_SUBJECT_IDS=true MODE=loso bash run.sh
```

### 📏 Evaluation protocol

**Default: the model is selected on a validation set, and the test results are averaged over three seeds.** `bash run.sh` with no variable set does all of it:

1. It trains with the seeds `0 1 2` (`SEEDS`), one complete run per seed.
2. In every run, 10% of the training set is held out as a validation set (`VAL_RATIO=0.1`). Training stops when the validation loss has not improved for 10 epochs (`EARLY_STOPPING_PATIENCE=10`), and the checkpoint with the lowest validation loss is then tested once. Its test metrics are written to `final_metrics.json`. The test accuracy is still logged after every epoch for the training curves, but it is not used to select the model or to stop training.
3. When the seeds are done, `aggregate_seeds.py` averages each subject over its seeds, and reports the mean and the standard deviation of these per-subject means across subjects.

```bash
cd Retrieval/
bash run.sh                          # ATMS, within-subject
ENCODER=NICE MODE=loso bash run.sh   # another encoder, leave-one-subject-out
```

Every run has its own folder, `outputs/retrieval/seed<N>/<mode>/<encoder>/<subject>/<run id>/`, with the per-epoch CSV, the training curves and `final_metrics.json`. The run id is the start time (`MM-DD_HH-MM`). A run does not write into the folder of another run: when a run of the same seed, mode, encoder and subject has started in the same minute, e.g. in a parallel job, the later one gets the id with a suffix (`_2`, `_3`, …).

The averages are written to `outputs/retrieval/`:

| File | Content |
|:-----|:--------|
| `aggregate_summary.csv` | Mean and standard deviation across subjects, one row per encoder and mode |
| `aggregate_per_subject.csv` | Mean and standard deviation across seeds, one row per subject |
| `aggregate_table.md` | The summary as Markdown tables |
| `aggregate_table.tex` | The summary as LaTeX table rows |

The tables cover every encoder and mode that has results for these seeds in the output folder, so after the script has been called for several encoders, the last call gives the complete table. The two table files have the rows and columns of the retrieval table of the paper; a cell without results is `--`. To make the tables again without training, run `python aggregate_seeds.py --results_dir ./outputs/retrieval`. The standard deviation is the sample standard deviation (`--ddof 1`, the default); `--ddof 0` gives the population standard deviation.

**Departing from the default.** Other settings remain possible, e.g. a single seed with `SEEDS="42"`. `run.sh` then prints a notice at the start of the run, and `aggregate_seeds.py` prints one above the summary table and writes it into the two table files. The notice appears when the model is not selected on a validation set (`VAL_RATIO=0` or `EARLY_STOPPING_PATIENCE=0`), when the number of seeds is not three, or when a subject lacks some of the seeds.

**Numbers in the paper.** The retrieval tables of the paper (arXiv / NeurIPS 2024) were produced with the code under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024), with a different protocol: the test set is evaluated after every epoch, and the reported number is the highest test accuracy reached during training. All methods in those tables, ATM and the baselines, are evaluated in this same way. The numbers of the default protocol above are therefore not directly comparable with them.

---

## 🎨 Task 2 — Image Reconstruction

Three benchmark scripts cover the full reconstruction pipeline.

### 🧠 2.1 High-Level Reconstruction

Entry point: **`Generation/benchmark.sh`**

ATMS encoder → Diffusion Prior → IP-Adapter + SDXL-Turbo.

```bash
cd Generation/
bash benchmark.sh
```

Per-subject pipeline: (1) train encoder with early stopping, (2) train diffusion prior, (3) generate and evaluate with 7 metrics, (4) aggregate cross-subject summary.

```bash
# Override subjects or resume from a checkpoint
SUBJECTS="sub-01 sub-08" bash benchmark.sh
RESUME=05-09_12-49 SUBJECTS=sub-01 bash benchmark.sh   # eval only
```

### 🖼️ 2.2 Low-Level Reconstruction

Entry point: **`Generation/benchmark_lowlevel.sh`**

EEG → SDXL-VAE latent encoder for pixel-level reconstruction.

```bash
cd Generation/
bash benchmark_lowlevel.sh
```

Prerequisite — pre-extract VAE latents:

```bash
python extract_vae_latents.py \
    --img_dir_training <TRAINING_IMAGES> \
    --img_dir_test <TEST_IMAGES> \
    --output_dir <LATENT_DIR>
```

### 🔀 2.3 Mixed High/Low-Level Reconstruction

Entry point: **`Generation/benchmark_mixed.sh`**

Blends high-level and low-level reconstructions at multiple α ratios.

```bash
cd Generation/
bash benchmark_mixed.sh
```

Requires checkpoints from both `benchmark.sh` and `benchmark_lowlevel.sh`.

```bash
ALPHAS="0.0 0.25 0.5 0.75 1.0" bash benchmark_mixed.sh
```

---

## 🧩 Use ATM-S from braindecode

The ATM-S encoder is part of [braindecode](https://braindecode.org) (`braindecode.models.ATMS`), so you can use it without this repository:

```bash
pip install --pre braindecode   # ATMS is in the development release until the next stable release
```

```python
import torch
from braindecode.models import ATMS

# THINGS-EEG2: 63 channels, 250 Hz, 0-1 s window
model = ATMS(n_chans=63, n_times=250)
x = torch.randn(8, 63, 250)                       # (batch, n_chans, n_times)
emb = model(x, return_features=True)["features"]  # (8, 1024), aligned with CLIP ViT-H-14 image features
```

`n_subjects` sets the number of learned subject tokens (1 for within-subject training, 10 for joint training on THINGS-EEG2), and `forward(x, subject_ids=...)` takes the subject index of each sample. For THINGS-MEG use `n_chans=271, n_times=200`.

---

## 📁 Project Structure

```
EEG_Image_decode/
├── Retrieval/
│   ├── run.sh              ← unified launcher
│   ├── train_unified.py
│   ├── eeg_encoders.py
│   ├── retrieval_engine.py
│   └── aggregate_seeds.py  ← average the results over seeds and subjects
├── Generation/
│   ├── benchmark.sh        ← high-level pipeline
│   ├── benchmark_lowlevel.sh
│   ├── benchmark_mixed.sh
│   ├── train.py / train_lowlevel.py / train_encoder.py
│   ├── evaluate.py / evaluate_lowlevel.py / evaluate_mixed.py
│   ├── pipeline.py / pipeline_lowlevel.py
│   └── diffusion_prior.py
├── EEG-preprocessing/
├── MEG-preprocessing/
├── models/                  # ATMS architecture + utilities
├── eegdatasets.py           # unified dataset loader
├── encoder_utils.py         # shared training utilities
└── pretrained_paths.py
```

---

## 🙏 Acknowledgements

- Data preprocessing and parts of the network follow [Song et al., Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/abs/2308.13234).
- We thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction); parts of the training scripts are based on [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2).
- Datasets: [THINGS-EEG2](https://www.sciencedirect.com/science/article/pii/S1053811922008758) (Gifford et al.) and [THINGS-MEG](https://elifesciences.org/articles/82580) (Hebart et al.).

---

## 📝 Related Citations

```bibtex
@inproceedings{li2024visual,
  author    = {Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  title     = {Visual Decoding and Reconstruction via {EEG} Embeddings with Guided Diffusion},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {102822--102864},
  year      = {2024},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2024/file/ba5f1233efa77787ff9ec015877dbd1f-Paper-Conference.pdf}
}
@inproceedings{li2025brainflora,
  title={BrainFLORA: Uncovering Brain Concept Representation via Multimodal Neural Embeddings},
  author={Li, Dongyang and Qin, Haoyang and Wu, Mingyang and Wei, Chen and Liu, Quanying},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={5577--5586},
  year={2025}
}
@inproceedings{li2026mindpilot,
  title={MindPilot: Closed-loop Visual Stimulation Optimization for Brain Modulation with {EEG}-guided Diffusion},
  author={Dongyang Li and Kunpeng Xie and Mingyang Wu and Yiwei Kong and Jiahua Tang and Haoyang Qin and Chen Wei and Quanying Liu},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=7jdmXx869Q}
}
```