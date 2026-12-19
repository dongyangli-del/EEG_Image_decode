<div align="center">

<h2 style="border-bottom: 1px solid lightgray;">Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion</h2>

<!-- Badges and Links Section -->
<div style="display: flex; align-items: center; justify-content: center;">

<p align="center">
  <a href="#">
  <p align="center">
    <a href='https://arxiv.org/pdf/2403.07721'><img src='http://img.shields.io/badge/Paper-arxiv.2403.07721-B31B1B.svg'></a>
    <a href='https://huggingface.co/datasets/LidongYang/EEG_Image_decode/tree/main'><img src='https://img.shields.io/badge/EEG Image decode-%F0%9F%A4%97%20Hugging%20Face-blue'></a>
  </p>
</p>


</div>

<br/>

</div>

<!-- 
<img src="imgs/bs=16_test_acc.png" alt="Framework" style="max-width: 90%; height: auto;"/> -->
<!-- 
<img src="imgs/test_acc.png" alt="Framework" style="max-width: 90%; height: auto;"/> -->

<!-- As the training epochs increases, the test set accuracy of different methods. (Top: batchsize is 16. Bottom: batchsize is 1024) -->

<!-- 
<img src="imgs/temporal_analysis.png" alt="Framework" style="max-width: 90%; height: auto;"/>
Examples of growing window image reconstruction with 5 different random seeds. -->


<img src="imgs/fig-framework.png" alt="Framework" style="max-width: 100%; height: auto;"/>
Framework of our proposed method.




<!--  -->
<img src="imgs/fig-genexample.png" alt="fig-genexample" style="max-width: 90%; height: auto;"/>  

Some examples of using EEG to reconstruct stimulus images.


## News:

> [!IMPORTANT]
> **[2026/05] Major Code Refactoring on [`develop`](https://github.com/dongyangli-del/EEG_Image_decode/tree/develop) branch!** The refactored codebase now supports:
> 1. **Validation split & early stopping**: Proper validation set partitioning with early stopping for model selection.
> 2. **End-to-end retrieval benchmark**: Standardized evaluation pipeline for retrieval tasks.
> 3. **Reconstruction benchmark (high-level + low-level)**: Complete image reconstruction evaluation combining both high-level semantic and low-level structural pipelines.
>
> Please switch to the `develop` branch for the latest features:
> ```bash
> git checkout develop
> ```

- [2024/09/26] Our paper is accepted to **NeurIPS 2024**.
- [2024/09/25] We have updated the [arxiv](https://arxiv.org/abs/2403.07721) paper.
- [2024/08/01] Update scripts for training and inference in different tasks.
- [2024/05/19] Update the dataset loading scripts.
- [2024/03/12] The [arxiv](https://arxiv.org/abs/2403.07721) paper is available.


<!-- ## Environment setup -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Environment setup</h2>

### Option 1: Using setup.sh (Recommended)

Run the setup script to create a conda environment with all dependencies:

```bash
. setup.sh
conda activate BCI
```

### Option 2: Using environment.yml

```bash
conda env create -f environment.yml
conda activate BCI
```

### Option 3: Using requirements.txt

```bash
conda create -n BCI python=3.12 -y
conda activate BCI
pip install torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```


<!-- ## Quick training and test  -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Quick training and test</h2>

If you want to quickly reproduce the results in the paper, please download the relevant files from [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode) first. It contains:
- `Preprocessed_data_250Hz/sub-01 … sub-10`: preprocessed THINGS-EEG data; `preprocessed_MEG/`: preprocessed THINGS-MEG data; `images_set.tar.gz`: stimulus images.
- `ViT-H-14_features_{train,test}.pt`: CLIP image features; `{train,test}_image_latent_512.pt`: SDXL VAE latents of the images.
- `emb_eeg/ATM_S_eeg_features_sub-XX_{train,test}.pt`: EEG embeddings produced by the trained ATM-S encoder.
- `fintune_ckpts/sub-XX/diffusion_prior.pt`: the diffusion prior of each subject.

The trained EEG encoder weights are not released. To reconstruct images without training the encoder, load `emb_eeg/` and `fintune_ckpts/` directly in `Generation_metrics_sub8.ipynb`; otherwise train the encoder with the scripts below. ATM-S is also available in [braindecode](https://braindecode.org) as `braindecode.models.ATMS`.
#### 1.Image Retrieval
We provide the script to learn the training strategy of EEG Encoder and verify it during training. In this task, we use **normalized clip embedding** to train EEG encoder. Please modify your data set path and run:
```
cd Retrieval/
python ATMS_retrieval.py --logger True --gpu cuda:0  --output_dir ./outputs/contrast
```
We also provide the script for ``joint subject training``, which aims to train all subjects jointly and test on a specific subject:
```
cd Retrieval/
python ATMS_retrieval_joint_train.py --joint_train --sub sub-01 True --logger True --gpu cuda:0  --output_dir ./outputs/contrast
```

Additionally, replicating the results of other methods (e.g. EEGNetV4) by run
```
cd Retrieval/
contrast_retrieval.py --encoder_type EEGNetv4_Encoder --epochs 100 --batch_size 1024
```

#### 2.Image Reconstruction
We provide quick training and inference scripts for ``clip pipeline`` of visual reconstruction. In this task, we use **the original clip embedding** to train EEG encoder. Please modify your data set path and run zero-shot on 200 classes test dataset:
```
# Train and generate eeg features in Subject 8
cd Generation/
python ATMS_reconstruction.py --insubject True --subjects sub-08 --logger True \
--gpu cuda:0  --output_dir ./outputs/contrast
```

```
# Reconstruct images in Subject 8
Generation_metrics_sub8.ipynb
```
This notebook runs the high-level pipeline only: EEG embedding → diffusion prior → IP-Adapter on SDXL-Turbo. The empty text prompt and `guidance_scale=0.0` are intended (SDXL-Turbo is used without classifier-free guidance).

We also provide scripts for image reconstruction combined ``with the low level pipeline``.
```
cd Generation/

# step 1: train vae encoder and then generate low level images
train_vae_latent_512_low_level_no_average.py

# step 2: load low level images and then reconstruct them
1x1024_reconstruct_sdxl.ipynb
```
The VAE is the frozen VAE of the SDXL pipeline (`pipe.vae`): step 1 maps EEG to its latents and decodes them into low-level images; step 2 encodes a low-level image with the same VAE and uses it as the img2img initialization (`img2img_strength=0.5`).


We provide scripts for caption generation combined ``with the semantic level pipeline``.
```
cd Generation/

# step 1: train feature adapter
image_adapter.ipynb

# step 2: get caption from eeg latent
GIT_caption_batch.ipynb

# step 3: load text prompt and then reconstruct images
1x1024_reconstruct_sdxl.ipynb
```
Step 2 writes the captions to `semantic_level_caption.txt`; step 3 passes a caption as `text_prompt` together with the low-level image. The paths in these notebooks are hard-coded and need to be adapted. The refactored [`develop`](https://github.com/dongyangli-del/EEG_Image_decode/tree/develop) branch has scripts for the low-level and mixed pipelines (`Generation/benchmark_lowlevel.sh`, `Generation/benchmark_mixed.sh`).

To evaluate the quality of the reconstructed images, modify the paths of the reconstructed images and the original stimulus images in the notebook and run:
```
#compute metrics, cited from MindEye
Reconstruction_Metrics_ATM.ipynb
```

<!-- ## Data availability -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Data availability</h2>

We provide you with the ``preprocessed EEG`` and ``preprocessed MEG`` data used in our paper at [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode), as well as the raw image data.


Note that the experimental paradigms of the THINGS-EEG and THINGS-MEG datasets themselves are different, so we will provide images and data for the two datasets separately.

You can also download the relevant THINGS-EEG data set and THINGS-MEG data set at osf.io.

The raw and preprocessed EEG dataset, the training and test images are available on [osf](https://osf.io/3jk45/).
- ``Raw EEG data:`` `../project_directory/eeg_dataset/raw_data/`.
- ``Preprocessed EEG data:`` `../project_directory/eeg_dataset/preprocessed_data/`.
- ``Training and test images:`` `../project_directory/image_set/`.


The raw and preprocessed MEG dataset, the training and test images are available on [OpenNEURO](https://openneuro.org/datasets/ds004212/versions/2.0.0).





<!-- ## EEG/MEG preprocessing -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">EEG/MEG preprocessing</h2>


Modify your path and execute the following code to perform the same preprocessing on the raw data as in our experiment:
```
cd EEG-preprocessing/
python EEG-preprocessing/preprocessing.py
```

```
cd MEG-preprocessing/
MEG-preprocessing/pre_possess.ipynb
```
Alternatively, download the preprocessed data used in this project from [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode).

## TODO
- [√] Release retrieval and reconstruction scripts.
- [√] Update training scripts of reconstruction pipeline.
- [ ] Adding validation sets improves performance evaluation accuracy.



<!-- ## Acknowledge -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Acknowledge</h2>

1.Thanks to Y Song et al. for their contribution in data set preprocessing and neural network structure, we refer to their work:</br>"[Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/pdf/2308.13234.pdf)".</br> Yonghao Song, Bingchuan Liu, Xiang Li, Nanlin Shi, Yijun Wang, and Xiaorong Gao. 

2.We also thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction) for providing the codes and the results. Some parts of the training script are based on [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2). Thanks for the awesome research works.

3.Here we provide our THING-EEG dataset cited in the paper:</br>"[A large and rich EEG dataset for modeling human visual object recognition](https://www.sciencedirect.com/science/article/pii/S1053811922008758?via%3Dihub)".</br>
Alessandro T. Gifford, Kshitij Dwivedi, Gemma Roig, Radoslaw M. Cichy.


4.Another used THINGS-MEG data set provides a reference:</br>"[THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior.](https://elifesciences.org/articles/82580.pdf)".</br> Hebart, Martin N., Oliver Contier, Lina Teichmann, Adam H. Rockter, Charles Y. Zheng, Alexis Kidder, Anna Corriveau, Maryam Vaziri-Pashkam, and Chris I. Baker.



<!-- ## Citation -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Citation</h2>

```bibtex
@inproceedings{li2024visual,
 author = {Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {A. Globerson and L. Mackey and D. Belgrave and A. Fan and U. Paquet and J. Tomczak and C. Zhang},
 pages = {102822--102864},
 publisher = {Curran Associates, Inc.},
 title = {Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
 url = {https://proceedings.neurips.cc/paper_files/paper/2024/file/ba5f1233efa77787ff9ec015877dbd1f-Paper-Conference.pdf},
 volume = {37},
 year = {2024}
}


@article{li2024visual,
  title={Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
  author={Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  journal={arXiv preprint arXiv:2403.07721},
  year={2024}
}
```
