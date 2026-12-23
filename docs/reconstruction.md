# Image reconstruction

| Benchmark | Launcher | Pipeline | Needs |
|:--|:--|:--|:--|
| High-level | `benchmark.sh` | ATM-S encoder → diffusion prior → IP-Adapter + SDXL-Turbo | — |
| Low-level | `benchmark_lowlevel.sh` | EEG → SDXL-VAE latent → image | VAE latents of the images |
| Mixed | `benchmark_mixed.sh` | α × high-level image + (1 − α) × low-level image | Checkpoints of the two benchmarks above |

```bash
cd Generation/

# High-level
bash benchmark.sh
SUBJECTS="sub-01 sub-08" bash benchmark.sh              # chosen subjects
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

## Notes

- **Steps.** For each subject, `benchmark.sh` trains the encoder, trains the diffusion prior, generates the test images and computes the metrics. It then summarises the metrics across subjects.
- **Metrics.** PixCorr, SSIM, AlexNet(2), AlexNet(5), InceptionV3, CLIP, EffNet-B, SwAV.
- **Latents.** `LATENT_DIR` is set at the top of `benchmark_lowlevel.sh` and `benchmark_mixed.sh`.
- **Model selection.** 10% of the training set is held out for validation, and the EEG encoders are selected on it. The diffusion prior is selected by its training loss. The benchmarks run with one seed (`SEED=42`).
- **Pretrained models.** See `PRETRAINED_ROOT` in [Data](data.md).
