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

**An EEG encoder aligned with CLIP, and a two-stage guided diffusion pipeline.<br>Images of unseen concepts retrieved and reconstructed from EEG.**

[News](#-news) · [Method](#-method) · [Quick start](#-quick-start) · [Data](#-data) · [Experiments](#-experiments) · [Evaluation](#-evaluation) · [braindecode](#-use-atm-s-from-braindecode) · [Citation](#-citation)

</div>

<div align="center">
  <img src="imgs/fig-genexample.png" alt="Images seen by a participant (rows labelled Seen) and the images reconstructed from the EEG (rows labelled Generated), for the best, median and worst reconstructions" width="100%">
</div>

<p align="center">
  <sub>Images seen by a participant (Seen) and the images reconstructed from the EEG recorded at the same time (Generated): the best, median and worst cases.</sub>
</p>

## 📰 News

- **2026-12-19** · 🔥 Check out our follow-up work **[BHA](https://github.com/ncclab-sustech/BHA)** (*Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding*, **ICLR 2027**). One brain encoder distils four vision teachers and decodes images from EEG, MEG, fMRI and MUA. [Paper](https://arxiv.org/abs/2611.36444) · [Project page](https://ncclab-sustech.github.io/BHA-project-page/) · [Demo](https://huggingface.co/spaces/LidongYang/BHA) · [Code](https://github.com/ncclab-sustech/BHA)
- **2026-12-19** · 🚀 The refactored code (formerly the `develop` branch) is now on `main`. The original NeurIPS 2024 scripts and notebooks are kept under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024).
- **2026-12-16** · 🧩 ATM-S is available in [braindecode](https://braindecode.org) as `braindecode.models.ATMS`; see [Use ATM-S from braindecode](#-use-atm-s-from-braindecode).
- **2024-09-26** · 🎉 Accepted to **NeurIPS 2024**.

## 🔬 Method

<div align="center">
  <img src="imgs/fig-framework.png" alt="Framework. Left: an EEG encoder is trained with a contrastive loss against CLIP image embeddings. Top right: zero-shot classification and retrieval. Bottom right: reconstruction with a diffusion prior, a low-level branch through the VAE latent, and SDXL-Turbo with IP-Adapter." width="100%">
</div>

<p align="center">
  <sub>Left: an EEG encoder is trained with a contrastive loss to align EEG embeddings with CLIP image embeddings. Top right: the EEG embeddings are used for zero-shot classification and retrieval. Bottom right: for reconstruction, a diffusion prior turns the EEG embedding into a CLIP image embedding, a second EEG encoder predicts the VAE latent of the image, and SDXL-Turbo with IP-Adapter generates the image. Details are in the <a href="https://arxiv.org/abs/2403.07721">paper</a>.</sub>
</p>

## ⚡ Quick start

Conda and a CUDA GPU are required. `setup.sh` creates the conda environment `BCI` (Python 3.12, PyTorch 2.5.0).

```bash
# 1. Environment
git clone https://github.com/dongyangli-del/EEG_Image_decode.git
cd EEG_Image_decode
. setup.sh && conda activate BCI

# 2. Data: download the preprocessed data (see "Data" below), then say where it is
export DATA_PATH=/path/to/Preprocessed_data_250Hz
export IMG_DIR_TRAINING=/path/to/images_set/training_images
export IMG_DIR_TEST=/path/to/images_set/test_images

# 3. Retrieval: ATM-S, within-subject, 10 subjects x 3 seeds, then the averaged test results
(cd Retrieval && bash run.sh)

# 4. Reconstruction: EEG encoder -> diffusion prior -> SDXL-Turbo, then the metrics
(cd Generation && bash benchmark.sh)
```

> [!TIP]
> To check the setup first, run one subject with one seed in `Retrieval/`: `SUBJECTS="sub-08" SEEDS="0" bash run.sh`. The script prints a notice that such a run does not follow the default [evaluation protocol](#-evaluation).

## 📦 Data

The preprocessed data are on [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode).

| Content | Files |
|:--|:--|
| Preprocessed EEG, THINGS-EEG2 | `Preprocessed_data_250Hz/sub-01 … sub-10` |
| Preprocessed MEG, THINGS-MEG | `preprocessed_MEG/` |
| Stimulus images | `images_set.tar.gz` → `training_images/`, `test_images/` |
| CLIP image features | `ViT-H-14_features_{train,test}.pt` |
| SDXL-VAE latents of the images | `{train,test}_image_latent_512.pt` |
| EEG embeddings of the trained ATM-S encoder | `emb_eeg/ATM_S_eeg_features_sub-XX_{train,test}.pt` |
| Diffusion prior of each subject | `fintune_ckpts/sub-XX/diffusion_prior.pt` |

The trained encoder weights are not released.

The scripts read the data location from environment variables:

| Variable | Points to |
|:--|:--|
| `DATA_PATH` | `Preprocessed_data_250Hz/` |
| `IMG_DIR_TRAINING` | `images_set/training_images/` |
| `IMG_DIR_TEST` | `images_set/test_images/` |
| `CLIP_FEATURES_DIR` | Optional, retrieval. Folder of `ViT-H-14_features_train.pt` and `ViT-H-14_features_test.pt`. A file that is missing there is computed with CLIP and saved there. Not set: `features/` at the repository root |
| `PRETRAINED_ROOT` | Optional, reconstruction. Folder with local copies of the generative models: `sdxl-turbo/`, `stable-diffusion-xl-base-1.0/` and `ip-adapter/` (see `pretrained_paths.py`). Not set: they are downloaded from the Hugging Face Hub on first use (`stabilityai/sdxl-turbo`, `stabilityai/stable-diffusion-xl-base-1.0`, `h94/IP-Adapter`) |

<details>
<summary><b>Raw data and preprocessing</b></summary>

The raw recordings are THINGS-EEG2 on [OSF](https://osf.io/3jk45/) and THINGS-MEG on [OpenNeuro ds004212](https://openneuro.org/datasets/ds004212/versions/2.0.0). To preprocess them yourself:

```bash
python EEG-preprocessing/preprocessing.py --sub 1 --project_dir /path/to/Things-EEG2/
python MEG-preprocessing/preprocess_meg.py --help
```

</details>

## 🧪 Experiments

| Task | Entry point | Pipeline |
|:--|:--|:--|
| [Image&nbsp;retrieval](#-image-retrieval) | `Retrieval/run.sh` | An EEG encoder is trained with a contrastive loss against CLIP features and tested on zero-shot 200-way retrieval |
| [High&#8209;level&nbsp;reconstruction](#-image-reconstruction) | `Generation/benchmark.sh` | ATM-S encoder → diffusion prior → IP-Adapter + SDXL-Turbo |
| [Low&#8209;level&nbsp;reconstruction](#-image-reconstruction) | `Generation/benchmark_lowlevel.sh` | EEG → SDXL-VAE latent → decoded image |
| [Mixed&nbsp;reconstruction](#-image-reconstruction) | `Generation/benchmark_mixed.sh` | The high-level and the low-level image are blended at several ratios α |

### 🔍 Image retrieval

```bash
cd Retrieval/
bash run.sh                                      # ATM-S, within-subject
MODE=loso bash run.sh                            # ATM-S, leave-one-subject-out
ENCODER=EEGNetv4_Encoder MODE=loso bash run.sh   # another encoder
```

Each call trains with three seeds, selects the model of every run on a validation set, and prints the test results averaged over the seeds. [Evaluation](#-evaluation) describes this protocol.

The variables at the top of `run.sh` configure a run. Any of them can be set inline, as above.

| Variable | Default | Description |
|:--|:--|:--|
| `ENCODER` | `ATMS` | EEG encoder: `ATMS` (ATM-S), `ATM_E` (ATM-E), `NICE`, `Projector` (MLP), `MetaEEG` (B.D.), `EEGNetv4_Encoder`, `EEGConformer_Encoder`, `EEGITNet_Encoder`, `ShallowFBCSPNet_Encoder`, `ATCNet_Encoder` |
| `MODE` | `intra` | `intra`: within-subject. `loso`: leave-one-subject-out. `joint`: one model for all subjects |
| `SUBJECTS` | all ten | Space-separated subject list, e.g. `SUBJECTS="sub-01 sub-08"` |
| `SEEDS` | `0 1 2` | Space-separated seeds: one complete run per seed, each in its own `seed<N>/` folder. A single seed has to be asked for, e.g. `SEEDS="42"` |
| `GPU` | `cuda:0` | Device |

<details>
<summary><b>More variables</b></summary>

| Variable | Default | Description |
|:--|:--|:--|
| `SEED` | — | Variable of earlier versions, kept as a short form: `SEED=42` is the same as `SEEDS="42"`. Ignored when `SEEDS` is set |
| `VAL_RATIO` | `0.1` | Share of the training set held out as the validation set. `0`: no validation set |
| `EARLY_STOPPING_PATIENCE` | `10` | Training stops when the validation loss has not improved for this many epochs. `0`: off, the last epoch is tested |
| `EPOCHS` | `500` | Maximum number of training epochs |
| `BATCH_SIZE` | `1024` | Batch size |
| `DATA_PATH` | — | Path to the preprocessed EEG data, see [Data](#-data) |
| `CLIP_FEATURES_DIR` | — | Folder of the CLIP features, see [Data](#-data) |
| `PER_SAMPLE_SUBJECT_IDS` | `false` | ATMS in `loso` / `joint` mode: give each sample the token of its own subject (see the next block) |
| `SHARED_TOKEN_PROB` | `0.3` | `loso` with the option above: share of training samples that get the shared token |

</details>

<details>
<summary><b>Subject tokens of ATMS in <code>loso</code> and <code>joint</code> mode</b></summary>

By default, all samples of a run get the same subject token. With `PER_SAMPLE_SUBJECT_IDS=true`:

- `joint`: each sample gets the token (and the input layer) of the subject it was recorded from, in training and test.
- `loso`: each training sample gets the token of its subject, or the shared token with probability `SHARED_TOKEN_PROB`. The held-out subject is tested with the shared token, and early stopping uses it too.

```bash
PER_SAMPLE_SUBJECT_IDS=true MODE=loso bash run.sh
```

</details>

### 🎨 Image reconstruction

| Benchmark | Entry point | Pipeline | Needs |
|:--|:--|:--|:--|
| High-level | `benchmark.sh` | ATM-S encoder → diffusion prior → IP-Adapter + SDXL-Turbo | — |
| Low-level | `benchmark_lowlevel.sh` | EEG → SDXL-VAE latent → decoded image | The SDXL-VAE latents of the images |
| Mixed | `benchmark_mixed.sh` | α × high-level image + (1 − α) × low-level image | The checkpoints of the two benchmarks above |

```bash
cd Generation/

# High-level
bash benchmark.sh
SUBJECTS="sub-01 sub-08" bash benchmark.sh              # only these subjects
RESUME=05-09_12-49 SUBJECTS=sub-01 bash benchmark.sh    # evaluation only, with the models of an earlier run

# Low-level: extract the VAE latents once, then train and evaluate
python extract_vae_latents.py \
    --img_dir_training <TRAINING_IMAGES> \
    --img_dir_test <TEST_IMAGES> \
    --output_dir <LATENT_DIR>
bash benchmark_lowlevel.sh

# Mixed
ALPHAS="0.0 0.25 0.5 0.75 1.0" bash benchmark_mixed.sh
```

For each subject, `benchmark.sh` trains the encoder, trains the diffusion prior, generates the test images and computes the reconstruction metrics (PixCorr, SSIM, AlexNet(2), AlexNet(5), InceptionV3, CLIP, EffNet-B, SwAV). It then summarises the metrics across subjects. `benchmark_lowlevel.sh` and `benchmark_mixed.sh` read the latents from `LATENT_DIR`, which is set at the top of each script.

## 📏 Evaluation

**A validation set is held out from the training set, and the model is selected on it. After training, the selected model is evaluated on the test set. This is done with three seeds, and the reported test result is the average over the three seeds.**

`bash run.sh` follows this protocol when no variable is set. The test set is not used to train, to stop training or to select the model.

| Step | What happens | Setting |
|:--|:--|:--|
| 1&nbsp;·&nbsp;Split | A part of the training set is held out as the validation set | `VAL_RATIO=0.1` |
| 2&nbsp;·&nbsp;Train | The encoder is trained on the rest. The loss on the validation set is computed after every epoch, and training stops when it has not improved for 10 epochs | `EARLY_STOPPING_PATIENCE=10` |
| 3&nbsp;·&nbsp;Select | The model of the epoch with the lowest validation loss is the selected model | — |
| 4&nbsp;·&nbsp;Test | After training, the selected model is evaluated on the test set, once | `final_metrics.json` |
| 5&nbsp;·&nbsp;Repeat | Steps 1 to 4 are one run. There is one run per seed | `SEEDS="0 1 2"` |
| 6&nbsp;·&nbsp;Report | The test results of the three seeds are averaged | `aggregate_seeds.py` |

The details of each step:

- **Validation set.** Within-subject (`intra`): of the ten training images of each of the 1,654 training concepts, one is held out, with all its repetitions. `loso` and `joint`: a random 10% of the training samples is held out. The split is drawn with the seed of the run.
- **Selected model.** The validation loss is the contrastive loss of training. It is computed with the exponential moving average of the weights (`EMA_DECAY=0.999`), and these averaged weights are the ones that are saved and tested.
- **Test set.** The 200 test concepts of THINGS-EEG2, none of which occurs in the training set, with one image each. The EEG of a test image is averaged over its 80 repetitions. In `loso`, the test data are those of the held-out subject.
- **Metrics.** 200-way top-1 and top-5 accuracy, and 2-way, 4-way and 10-way accuracy (`final_metrics.json` also holds 50-way and 100-way). For fewer than 200 ways, the distractors of each test sample are drawn at random from the other test images.
- **Reported numbers.** The result of a subject is its mean over the three seeds. The tables give the mean and the standard deviation of these per-subject results across subjects. The standard deviation is the sample standard deviation (`--ddof 1`, the default of `aggregate_seeds.py`); `--ddof 0` gives the population standard deviation.

> [!NOTE]
> The test accuracy is still computed after every epoch and plotted in the training curves. It is not used to stop training or to select the model.

<details>
<summary><b>Output files</b></summary>

Every run has its own folder, `outputs/retrieval/seed<N>/<mode>/<encoder>/<subject>/<run id>/`, with the per-epoch CSV, the training curves and `final_metrics.json`. The run id is the start time (`MM-DD_HH-MM`); a run that starts in the same minute as another run of the same seed, mode, encoder and subject gets a suffix (`_2`, `_3`, …), so no run writes into the folder of another. When the seeds are done, `run.sh` calls `aggregate_seeds.py`, which writes to `outputs/retrieval/`:

| File | Content |
|:--|:--|
| `aggregate_summary.csv` | Mean and standard deviation across subjects, one row per encoder and mode |
| `aggregate_per_subject.csv` | Mean and standard deviation across seeds, one row per subject |
| `aggregate_table.md` | The summary as Markdown tables |
| `aggregate_table.tex` | The summary as LaTeX table rows |

The tables cover every encoder and mode that has results for these seeds in the output folder, so after `run.sh` has been called for several encoders, the last call gives the complete table. The two table files have the rows and columns of the retrieval table of the paper; a cell without results is `--`. To make the tables again without training:

```bash
python aggregate_seeds.py --results_dir ./outputs/retrieval
```

</details>

**Other settings.** Runs that depart from the protocol remain possible, e.g. a single seed with `SEEDS="42"`. `run.sh` then prints a notice at the start of the run, and `aggregate_seeds.py` prints one above the summary table and writes it into the two table files. The notice appears when the model is not selected on a validation set (`VAL_RATIO=0` or `EARLY_STOPPING_PATIENCE=0`), when the number of seeds is not three, or when a subject lacks some of the seeds.

**Reconstruction.** The protocol above is that of the retrieval launcher. The reconstruction benchmarks also hold out 10% of the training set and select the EEG encoders on it; the diffusion prior, which is trained on the frozen encoder, is selected by its training loss. They run with one seed (`SEED=42`) and report the mean and the standard deviation across subjects.

> [!IMPORTANT]
> **Numbers in the paper.** The retrieval tables of the paper (arXiv / NeurIPS 2024) were produced with the code under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024), with a different protocol: the test set is evaluated after every epoch, and the reported number is the highest test accuracy reached during training. All methods in those tables, ATM and the baselines, are evaluated in this same way. The numbers of the protocol above are therefore not directly comparable with them.

## 🧩 Use ATM-S from braindecode

The ATM-S encoder is part of [braindecode](https://braindecode.org) as `braindecode.models.ATMS`, so it can be used without this repository.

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

| Argument | Meaning |
|:--|:--|
| `n_chans`, `n_times` | Input size: `63, 250` for THINGS-EEG2, `271, 200` for THINGS-MEG |
| `n_subjects` | Number of learned subject tokens: 1 for within-subject training, 10 for joint training on THINGS-EEG2 |
| `forward(x, subject_ids=...)` | Takes the subject index of each sample |

## 📁 Repository layout

| Path | Content |
|:--|:--|
| `Retrieval/` | `run.sh`, the launcher; `train_unified.py`, `retrieval_engine.py` and `eeg_encoders.py`, training and evaluation; `aggregate_seeds.py`, the averages over seeds and subjects |
| `Generation/` | `benchmark.sh`, `benchmark_lowlevel.sh` and `benchmark_mixed.sh`, the three reconstruction benchmarks, with their training (`train*.py`), generation (`pipeline*.py`, `diffusion_prior.py`) and evaluation (`evaluate*.py`) scripts |
| `EEG-preprocessing/`, `MEG-preprocessing/` | Preprocessing of the raw recordings |
| `models/` | The ATM-S architecture, the losses and utilities |
| `eegdatasets.py` | Dataset loader of all tasks |
| `encoder_utils.py` | Training utilities shared by the tasks |
| `pretrained_paths.py` | Where the pretrained generative models are read from |

## 📝 Citation

If this repository is useful for your research, please cite the paper.

```bibtex
@inproceedings{li2024visual,
  title     = {Visual Decoding and Reconstruction via {EEG} Embeddings
               with Guided Diffusion},
  author    = {Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and
               Liu, Quanying},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {102822--102864},
  year      = {2024},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2024/file/ba5f1233efa77787ff9ec015877dbd1f-Paper-Conference.pdf}
}
```

Related work from our group:

```bibtex
@inproceedings{li2025brainflora,
  title     = {BrainFLORA: Uncovering Brain Concept Representation via
               Multimodal Neural Embeddings},
  author    = {Li, Dongyang and Qin, Haoyang and Wu, Mingyang and Wei, Chen and
               Liu, Quanying},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages     = {5577--5586},
  year      = {2025}
}

@inproceedings{li2026mindpilot,
  title     = {MindPilot: Closed-loop Visual Stimulation Optimization for
               Brain Modulation with {EEG}-guided Diffusion},
  author    = {Dongyang Li and Kunpeng Xie and Mingyang Wu and Yiwei Kong and
               Jiahua Tang and Haoyang Qin and Chen Wei and Quanying Liu},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=7jdmXx869Q}
}
```

## 🙏 Acknowledgements

We thank the authors of the work this repository builds on.

- **Data preprocessing and parts of the network** · [Song et al., Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/abs/2308.13234)
- **Parts of the training scripts** · [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2); we also thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction)
- **Datasets** · [THINGS-EEG2](https://www.sciencedirect.com/science/article/pii/S1053811922008758) (Gifford et al.) and [THINGS-MEG](https://elifesciences.org/articles/82580) (Hebart et al.)

## ⚖️ License

The code is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
