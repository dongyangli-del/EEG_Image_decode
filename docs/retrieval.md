# Image retrieval

`Retrieval/run.sh` trains an EEG encoder with a contrastive loss against CLIP features and tests it on zero-shot 200-way retrieval. Without any variable set, it follows the [evaluation protocol](evaluation.md).

```bash
cd Retrieval/
bash run.sh                                      # ATM-S, within-subject
MODE=loso bash run.sh                            # ATM-S, leave-one-subject-out
DATASET=things-meg bash run.sh                   # ATM-S on THINGS-MEG, within-subject
ENCODER=EEGNetv4_Encoder MODE=loso bash run.sh   # another encoder
```

## Variables

| Variable | Default | Description |
|:--|:--|:--|
| `DATASET` | `things-eeg2` | `things-eeg2` or `things-meg`, see [Data](data.md#things-meg). Sets the subjects, the shape of the signal and the output folder (`outputs/retrieval_things-meg/`). THINGS-MEG: tested with ATM-S only |
| `ENCODER` | `ATMS` | EEG encoder, see [Encoders](#encoders) |
| `MODE` | `intra` | `intra`: within-subject. `loso`: leave-one-subject-out. `joint`: one model for all subjects |
| `SUBJECTS` | all of the dataset | Space-separated list, e.g. `SUBJECTS="sub-01 sub-08"` |
| `SEEDS` | `0 1 2` | Space-separated list. One complete run per seed, in its own `seed<N>/` folder |
| `SEED` | — | Short form for one seed: `SEED=42` is `SEEDS="42"`. Ignored when `SEEDS` is set |
| `VAL_RATIO` | `0.1` | Share of the training set held out for validation. `0`: no validation set |
| `EARLY_STOPPING_PATIENCE` | `10` | Epochs without a better validation loss before training stops. The first `1 / (1 - EMA_DECAY)` steps are not counted. `0`: off, the last epoch is tested |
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

All encoders are trained in the same way: L2-normalised features, initial temperature 0.07, no log-softmax after the output layer. In the original scripts (tag `neurips2024`) the features were not normalised (except those of MLP), the initial temperature of MLP and B.D. was 0.01, and EEGConformer, EEGITNet, ShallowNet and ATCNet ended with a log-softmax, so results of the two versions are not comparable.

## Subject tokens

ATMS has a learned token per subject. By default, all samples of a run get the same token. With `PER_SAMPLE_SUBJECT_IDS=true`:

- `joint`: each sample gets the token and the input layer of its subject, in training and test.
- `loso`: each training sample gets the token of its subject, or the shared token with probability `SHARED_TOKEN_PROB`. The held-out subject is tested with the shared token, and early stopping uses it too.

```bash
PER_SAMPLE_SUBJECT_IDS=true MODE=loso bash run.sh
```
