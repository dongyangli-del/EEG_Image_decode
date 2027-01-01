# Data

## Preprocessed data

The preprocessed data are on [Hugging Face](https://huggingface.co/datasets/LidongYang/EEG_Image_decode). The trained encoder weights are not released.

| Content | Files |
|:--|:--|
| Preprocessed EEG, THINGS-EEG2 | `Preprocessed_data_250Hz/sub-01 … sub-10` |
| Preprocessed MEG, THINGS-MEG | `preprocessed_MEG/` |
| Stimulus images | `images_set.tar.gz` → `training_images/`, `test_images/` |
| CLIP image features | `ViT-H-14_features_{train,test}.pt` |
| SDXL-VAE latents of the images | `{train,test}_image_latent_512.pt` |
| EEG embeddings of the trained ATM-S encoder | `emb_eeg/ATM_S_eeg_features_sub-XX_{train,test}.pt` |
| Diffusion prior of each subject | `fintune_ckpts/sub-XX/diffusion_prior.pt` |

## Paths

The launchers read the paths from environment variables.

| Variable | Folder | Used by |
|:--|:--|:--|
| `DATA_PATH` | `Preprocessed_data_250Hz/` | all launchers |
| `IMG_DIR_TRAINING` | `images_set/training_images/` | all launchers |
| `IMG_DIR_TEST` | `images_set/test_images/` | all launchers |
| `CLIP_FEATURES_DIR` | CLIP features | retrieval, optional |
| `PRETRAINED_ROOT` | SDXL-Turbo, SDXL-base, IP-Adapter | reconstruction, optional |

- `CLIP_FEATURES_DIR` not set: `features/` at the repository root is used. A feature file that is missing is computed with CLIP and saved there.
- THINGS-MEG has other images than THINGS-EEG2 and needs its own CLIP features. `CLIP_FEATURES_DIR` not set: `features/things-meg/` is used.
- `PRETRAINED_ROOT` not set: the models are downloaded from the Hugging Face Hub on first use. Set: the folder holds `sdxl-turbo/`, `stable-diffusion-xl-base-1.0/` and `ip-adapter/` (see `pretrained_paths.py`).

## THINGS-MEG

`preprocessed_MEG/` has one folder per subject with the epochs of 0-1 s (271 channels, 200 Hz) and the images in `images_set.tar.gz`. 1,654 training concepts with 12 images each, shown once, and 200 test images, shown 12 times. Training expects z-scored data, with the mean and standard deviation of the training data of each subject:

```bash
python MEG-preprocessing/preprocess_meg.py --skip_fif2pkl --skip_organize \
    --output_dir /path/to/preprocessed_MEG --zscore_dir /path/to/preprocessed_MEG_zscore
```

Then set `DATA_PATH` to the folder given as `--zscore_dir`, and `IMG_DIR_TRAINING` and `IMG_DIR_TEST` to the image folders of THINGS-MEG.

## Raw data

THINGS-EEG2 is on [OSF](https://osf.io/3jk45/), THINGS-MEG on [OpenNeuro ds004212](https://openneuro.org/datasets/ds004212/versions/2.0.0).

```bash
python EEG-preprocessing/preprocessing.py --sub 1 --project_dir /path/to/Things-EEG2/
python MEG-preprocessing/preprocess_meg.py --help
```
