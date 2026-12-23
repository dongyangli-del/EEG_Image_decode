# Image retrieval

`Retrieval/run.sh` trains an EEG encoder with a contrastive loss against CLIP features and tests it on zero-shot 200-way retrieval. Without any variable set, it follows the [evaluation protocol](evaluation.md).

```bash
cd Retrieval/
bash run.sh                                      # ATM-S, within-subject
MODE=loso bash run.sh                            # ATM-S, leave-one-subject-out
ENCODER=EEGNetv4_Encoder MODE=loso bash run.sh   # another encoder
```

## Variables

| Variable | Default | Description |
|:--|:--|:--|
| `ENCODER` | `ATMS` | EEG encoder, see [Encoders](#encoders) |
| `MODE` | `intra` | `intra`: within-subject. `loso`: leave-one-subject-out. `joint`: one model for all subjects |
| `SUBJECTS` | all ten | Space-separated list, e.g. `SUBJECTS="sub-01 sub-08"` |
| `SEEDS` | `0 1 2` | Space-separated list. One complete run per seed, in its own `seed<N>/` folder |
| `SEED` | — | Short form for one seed: `SEED=42` is `SEEDS="42"`. Ignored when `SEEDS` is set |
| `VAL_RATIO` | `0.1` | Share of the training set held out for validation. `0`: no validation set |
| `EARLY_STOPPING_PATIENCE` | `10` | Epochs without a better validation loss before training stops. `0`: off, the last epoch is tested |
| `EPOCHS` | `500` | Maximum number of epochs |
| `BATCH_SIZE` | `1024` | Batch size |
| `GPU` | `cuda:0` | Device |
| `DATA_PATH` | — | Preprocessed EEG data, see [Data](data.md) |
| `CLIP_FEATURES_DIR` | — | CLIP features, see [Data](data.md) |
| `PER_SAMPLE_SUBJECT_IDS` | `false` | See [Subject tokens](#subject-tokens) |
| `SHARED_TOKEN_PROB` | `0.3` | See [Subject tokens](#subject-tokens) |

## Encoders

| `ENCODER` | Name in the paper |
|:--|:--|
| `ATMS` | ATM-S |
| `ATM_E` | ATM-E |
| `NICE` | NICE |
| `Projector` | MLP |
| `MetaEEG` | B.D. |
| `EEGNetv4_Encoder` | EEGNetV4 |
| `EEGConformer_Encoder` | EEGConformer |
| `EEGITNet_Encoder` | EEGITNet |
| `ShallowFBCSPNet_Encoder` | ShallowNet |
| `ATCNet_Encoder` | — |

## Subject tokens

ATMS has a learned token per subject. By default, all samples of a run get the same token. With `PER_SAMPLE_SUBJECT_IDS=true`:

- `joint`: each sample gets the token and the input layer of its subject, in training and test.
- `loso`: each training sample gets the token of its subject, or the shared token with probability `SHARED_TOKEN_PROB`. The held-out subject is tested with the shared token, and early stopping uses it too.

```bash
PER_SAMPLE_SUBJECT_IDS=true MODE=loso bash run.sh
```
