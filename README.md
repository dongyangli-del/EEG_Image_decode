<div align="center">

<h1>Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion</h1>

<p>
  <b><a href="https://dongyangli-del.github.io/">Dongyang Li</a><sup>*</sup> · <a href="https://hedges0-0.github.io/">Chen Wei</a><sup>*</sup> · <a href="https://github.com/1275673085/">Shiying Li</a> · <a href="https://phyever.github.io/">Jiachen Zou</a> · <a href="https://faculty.sustech.edu.cn/liuqy/en/">Quanying Liu</a><sup>†</sup></b><br>
  Southern University of Science and Technology<br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author
</p>

[![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-0b5fff?style=for-the-badge)](https://proceedings.neurips.cc/paper_files/paper/2024/file/ba5f1233efa77787ff9ec015877dbd1f-Paper-Conference.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2403.07721-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.07721)
[![Dataset](https://img.shields.io/badge/Dataset-ff7a00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/LidongYang/EEG_Image_decode)
[![braindecode](https://img.shields.io/badge/braindecode-ATMS-2ea44f?style=for-the-badge&logo=python&logoColor=white)](#-use-atm-s-from-braindecode)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-555555?style=for-the-badge)](LICENSE)

[![Follow-up: BHA, ICLR 2027](https://img.shields.io/badge/Follow--up-BHA_%C2%B7_ICLR_2027-8250df?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ncclab-sustech/BHA)

**An EEG encoder aligned with CLIP, and a two-stage guided diffusion pipeline.<br>Images of unseen concepts retrieved and reconstructed from EEG.**

[News](#-news) · [Method](#-method) · [Quick start](#-quick-start) · [Experiments](#-experiments) · [Evaluation](#-evaluation) · [braindecode](#-use-atm-s-from-braindecode) · [Docs](#-documentation) · [Citation](#-citation)

</div>

<div align="center">
  <img src="imgs/fig-genexample.png" alt="Images seen by a participant (rows labelled Seen) and their reconstructions from EEG (rows labelled Generated)" width="100%">
</div>

<p align="center">
  Images seen by a participant (Seen) and their reconstructions from EEG (Generated).
</p>

## 📰 News

- **2026-12-19** · 🔥 Check out our follow-up work **[BHA](https://github.com/ncclab-sustech/BHA)** (*Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding*, **ICLR 2027**). One brain encoder distils four vision teachers and decodes images from EEG, MEG, fMRI and MUA. [Paper](https://arxiv.org/abs/2611.36444) · [Project page](https://ncclab-sustech.github.io/BHA-project-page/) · [Demo](https://huggingface.co/spaces/LidongYang/BHA) · [Code](https://github.com/ncclab-sustech/BHA)
- **2026-12-19** · 🚀 The refactored code (formerly the `develop` branch) is now on `main`. The original NeurIPS 2024 scripts and notebooks are kept under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024).
- **2026-12-16** · 🧩 ATM-S is available in [braindecode](https://braindecode.org) as `braindecode.models.ATMS`; see [Use ATM-S from braindecode](#-use-atm-s-from-braindecode).
- **2024-09-26** · 🎉 Accepted to **NeurIPS 2024**.

## 🔬 Method

<div align="center">
  <img src="imgs/fig-framework.png" alt="Framework: contrastive alignment of the EEG encoder with CLIP, zero-shot classification and retrieval, and image reconstruction" width="100%">
</div>

<p align="center">
  Left: contrastive alignment of the EEG encoder with CLIP. Top right: zero-shot classification and retrieval. Bottom right: image reconstruction. Details are in the <a href="https://arxiv.org/abs/2403.07721">paper</a>.
</p>

## ⚡ Quick start

Conda and a CUDA GPU are required.

```bash
git clone https://github.com/dongyangli-del/EEG_Image_decode.git
cd EEG_Image_decode
. setup.sh && conda activate BCI
```

Download the preprocessed data from [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode), then run:

```bash
# 1. Where the data are
export DATA_PATH=/path/to/Preprocessed_data_250Hz
export IMG_DIR_TRAINING=/path/to/images_set/training_images
export IMG_DIR_TEST=/path/to/images_set/test_images

# 2. Retrieval: ATM-S, within-subject, 10 subjects x 3 seeds, then the averaged test results
(cd Retrieval && bash run.sh)

# 3. Reconstruction: EEG encoder -> diffusion prior -> SDXL-Turbo, then the metrics
(cd Generation && bash benchmark.sh)
```

> [!TIP]
> `SUBJECTS="sub-08" SEEDS="0" bash run.sh` runs one subject with one seed, as a quick check of the setup.

## 🧪 Experiments

| Task | Launcher | Pipeline |
|:--|:--|:--|
| Image&nbsp;retrieval | `Retrieval/run.sh` | EEG encoder trained against CLIP features, zero-shot 200-way retrieval |
| High&#8209;level&nbsp;reconstruction | `Generation/benchmark.sh` | EEG encoder → diffusion prior → IP-Adapter + SDXL-Turbo |
| Low&#8209;level&nbsp;reconstruction | `Generation/benchmark_lowlevel.sh` | EEG → SDXL-VAE latent → image |
| Mixed&nbsp;reconstruction | `Generation/benchmark_mixed.sh` | Blend of the high-level and the low-level image |

The variables at the top of each launcher configure it:

```bash
cd Retrieval/
MODE=loso bash run.sh                         # leave-one-subject-out
ENCODER=EEGNetv4_Encoder bash run.sh          # another encoder

cd ../Generation/
SUBJECTS="sub-01 sub-08" bash benchmark.sh    # chosen subjects
```

The [retrieval](docs/retrieval.md) and [reconstruction](docs/reconstruction.md) guides list all variables.

## 📏 Evaluation

**Models are selected on a validation set, and test results are averaged over three seeds.**

| # | Step | Setting |
|:--:|:--|:--|
| 1 | Hold out a validation set from the training set | `VAL_RATIO=0.1` |
| 2 | Select the model with the lowest validation loss | `EARLY_STOPPING_PATIENCE=10` |
| 3 | After training, test the selected model once | `final_metrics.json` |
| 4 | Repeat with three seeds | `SEEDS="0 1 2"` |
| 5 | Average the three test results | `aggregate_seeds.py` |

`Retrieval/run.sh` does this by default. The test set plays no part in training, early stopping or model selection. Details: [evaluation guide](docs/evaluation.md).

ATM-S on THINGS-EEG2 with this protocol (Table A.8 of the [arXiv paper](https://arxiv.org/abs/2403.07721)):

<p align="center">
  <img src="imgs/table_val_selection.png" alt="Table A.8 of the paper: zero-shot retrieval of ATM-S on THINGS-EEG2 with model selection on a validation set, averaged over three seeds. Within-subject: Top-1 30.27 ± 7.67, Top-5 62.65 ± 8.44. Cross-subject: Top-1 11.97 ± 2.28, Top-5 32.37 ± 4.69" width="90%">
</p>

> [!NOTE]
> For its other retrieval results, the paper states (Sec. 3.2): "We take the highest test accuracy in the evaluation process as the statistical result." They are not directly comparable with the table above. The original scripts are kept under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024).

## 🧩 Use ATM-S from braindecode

ATM-S is part of [braindecode](https://braindecode.org) as `braindecode.models.ATMS`.

```bash
pip install --pre braindecode   # ATMS is in the development release until the next stable release
```

```python
import torch
from braindecode.models import ATMS

model = ATMS(n_chans=63, n_times=250)             # THINGS-EEG2: 63 channels, 250 Hz, 0-1 s window
x = torch.randn(8, 63, 250)                       # (batch, n_chans, n_times)
emb = model(x, return_features=True)["features"]  # (8, 1024), aligned with CLIP ViT-H-14 image features
```

`n_subjects` sets the number of subject tokens, and `forward(x, subject_ids=...)` takes the subject of each sample. THINGS-MEG: `n_chans=271, n_times=200`.

## 📚 Documentation

| Guide | What it covers |
|:--|:--|
| [Data](docs/data.md) | Files on Hugging Face, paths, raw data and preprocessing |
| [Retrieval](docs/retrieval.md) | Variables of `run.sh`, encoders, subject tokens |
| [Reconstruction](docs/reconstruction.md) | The three benchmarks, their inputs and metrics |
| [Evaluation](docs/evaluation.md) | The protocol in detail, output files, numbers in the paper |

<details>
<summary><b>Repository layout</b></summary>

```text
Retrieval/           run.sh, training and evaluation, aggregate_seeds.py
Generation/          benchmark.sh, benchmark_lowlevel.sh, benchmark_mixed.sh and their scripts
EEG-preprocessing/   preprocessing of THINGS-EEG2
MEG-preprocessing/   preprocessing of THINGS-MEG
models/              ATM-S architecture, losses, utilities
docs/                guides
eegdatasets.py       dataset loader
encoder_utils.py     shared training utilities
pretrained_paths.py  locations of the pretrained generative models
```

</details>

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
  author    = {Li, Dongyang and Xie, Kunpeng and Wu, Mingyang and Kong, Yiwei and
               Tang, Jiahua and Qin, Haoyang and Wei, Chen and Liu, Quanying},
  booktitle = {International Conference on Learning Representations},
  volume    = {2026},
  pages     = {111306--111350},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/file/b4dde7f1bc45bf9c0fda8db8f272b758-Paper-Conference.pdf}
}
```

## 🙏 Acknowledgements

We thank the authors of the work this repository builds on.

- **Data preprocessing and parts of the network** · [Song et al., Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/abs/2308.13234)
- **Parts of the training scripts** · [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2); we also thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction)
- **Datasets** · [THINGS-EEG2](https://www.sciencedirect.com/science/article/pii/S1053811922008758) (Gifford et al.) and [THINGS-MEG](https://elifesciences.org/articles/82580) (Hebart et al.)

## ⚖️ License

The code is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
