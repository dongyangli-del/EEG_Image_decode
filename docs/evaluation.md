# Evaluation protocol

Retrieval results are test results of models selected on a validation set, averaged over three seeds. `bash run.sh` follows this protocol when no variable is set.

## Steps

| # | Step | Setting |
|:--:|:--|:--|
| 1 | A validation set is held out from the training set | `VAL_RATIO=0.1` |
| 2 | The encoder is trained on the rest. Training stops when the validation loss has not improved for 10 epochs, counted after the warm-up of the averaged weights (1,000 steps) | `EARLY_STOPPING_PATIENCE=10` |
| 3 | The model of the epoch with the lowest validation loss is selected | — |
| 4 | After training, the selected model is evaluated on the test set, once | `final_metrics.json` |
| 5 | Steps 1 to 4 are run with three seeds | `SEEDS="0 1 2"` |
| 6 | The test results of the three seeds are averaged | `aggregate_seeds.py` |

The test accuracy is still computed after every epoch and plotted in the training curves. It is not used to stop training or to select the model.

## Details

| Item | Rule |
|:--|:--|
| Validation&nbsp;set | `intra`: one of the ten training images of each of the 1,654 training concepts, with all its repetitions (THINGS-MEG: one of twelve, shown once). `loso`, `joint`: a random 10% of the training samples; their images also occur in the training set, seen by other subjects. The split is drawn with the seed of the run |
| Selected&nbsp;model | The validation loss is the contrastive loss of training, computed with the exponential moving average of the weights (`EMA_DECAY=0.999`). These averaged weights are saved and tested |
| Test&nbsp;set | The 200 test concepts of the dataset, none of which is in the training set, one image each. The signal of a test image is averaged over its repetitions: 80 in THINGS-EEG2, 12 in THINGS-MEG. `loso`: the data of the held-out subject |
| Metrics | 200-way top-1 and top-5, and 2-way, 4-way and 10-way accuracy. Below 200 ways, the distractors of a test sample are drawn at random from the other test images |
| Reported&nbsp;numbers | Per subject: the mean over the three seeds. Tables: mean and standard deviation of these per-subject results across subjects. Sample standard deviation by default; `--ddof 0` gives the population one |

## Output files

Every run writes to `outputs/retrieval/seed<N>/<mode>/<encoder>/<subject>/<run id>/`: the per-epoch CSV, the training curves and `final_metrics.json`. With `DATASET=things-meg` the folder is `outputs/retrieval_things-meg/`. The run id is the start time (`MM-DD_HH-MM`).

When the seeds are done, `run.sh` calls `aggregate_seeds.py`, which writes to `outputs/retrieval/`:

| File | Content |
|:--|:--|
| `aggregate_summary.csv` | Mean and standard deviation across subjects, one row per encoder and mode |
| `aggregate_per_subject.csv` | Mean and standard deviation across seeds, one row per subject |
| `aggregate_table.md` | The summary as Markdown tables |
| `aggregate_table.tex` | The summary as LaTeX table rows |

The tables cover every encoder and mode with results for these seeds. To make them again without training:

```bash
python aggregate_seeds.py --results_dir ./outputs/retrieval
```

## Other settings

Runs outside the protocol remain possible, e.g. a single seed with `SEEDS="42"`. `run.sh` and `aggregate_seeds.py` then print a notice, and the notice is written into the two table files. It appears when:

- the model is not selected on a validation set (`VAL_RATIO=0` or `EARLY_STOPPING_PATIENCE=0`),
- the number of seeds is not three, or
- a subject lacks some of the seeds.

## Reconstruction benchmarks

The protocol above is that of `Retrieval/run.sh`. The reconstruction benchmarks select the EEG encoders on a validation set as well, and run with one seed; see [Reconstruction](reconstruction.md).

## Results

Zero-shot retrieval on THINGS-EEG2 with this protocol, accuracy in % (mean ± standard deviation across the 10 subjects). Top-1 and Top-5 are 200-way. Bold: highest mean, underlined: second highest. The same numbers are in Table A.7 of the [updated paper (PDF, January 2027)](https://github.com/dongyangli-del/EEG_Image_decode/releases/download/paper-2027-01/ATM-S_paper_updated.pdf).

**Within-subject** (`MODE=intra`)

| Encoder | 2-way | 4-way | 10-way | Top-1 | Top-5 |
|:--|:--:|:--:|:--:|:--:|:--:|
| **ATM-S** | **95.57&nbsp;±&nbsp;1.51** | **89.78&nbsp;±&nbsp;3.18** | **77.90&nbsp;±&nbsp;5.57** | **30.27&nbsp;±&nbsp;7.67** | **62.65&nbsp;±&nbsp;8.44** |
| NICE | 91.80&nbsp;±&nbsp;2.85 | 81.97&nbsp;±&nbsp;5.19 | 66.25&nbsp;±&nbsp;6.91 | 18.60&nbsp;±&nbsp;5.20 | 45.83&nbsp;±&nbsp;9.14 |
| EEGITNet | <ins>94.12&nbsp;±&nbsp;2.08</ins> | <ins>86.05&nbsp;±&nbsp;4.58</ins> | <ins>71.27&nbsp;±&nbsp;5.95</ins> | <ins>20.78&nbsp;±&nbsp;5.32</ins> | <ins>52.12&nbsp;±&nbsp;9.56</ins> |
| EEGNetV4 | 93.23&nbsp;±&nbsp;3.25 | 84.43&nbsp;±&nbsp;5.67 | 68.20&nbsp;±&nbsp;8.19 | 20.47&nbsp;±&nbsp;6.82 | 48.82&nbsp;±&nbsp;11.10 |
| EEGConformer | 92.65&nbsp;±&nbsp;1.75 | 82.77&nbsp;±&nbsp;3.62 | 66.15&nbsp;±&nbsp;6.17 | 16.53&nbsp;±&nbsp;4.16 | 43.82&nbsp;±&nbsp;6.93 |
| ShallowNet | 90.82&nbsp;±&nbsp;2.84 | 79.75&nbsp;±&nbsp;5.26 | 62.37&nbsp;±&nbsp;8.21 | 15.77&nbsp;±&nbsp;4.87 | 40.43&nbsp;±&nbsp;8.80 |
| MLP | 86.78&nbsp;±&nbsp;2.52 | 73.27&nbsp;±&nbsp;3.98 | 53.47&nbsp;±&nbsp;5.66 | 10.87&nbsp;±&nbsp;2.19 | 31.83&nbsp;±&nbsp;5.08 |
| B.D. | 87.23&nbsp;±&nbsp;4.17 | 71.85&nbsp;±&nbsp;6.43 | 51.40&nbsp;±&nbsp;7.16 | 10.35&nbsp;±&nbsp;4.16 | 29.73&nbsp;±&nbsp;7.57 |

**Cross-subject**, leave-one-subject-out (`MODE=loso`)

| Encoder | 2-way | 4-way | 10-way | Top-1 | Top-5 |
|:--|:--:|:--:|:--:|:--:|:--:|
| **ATM-S** | <ins>87.80&nbsp;±&nbsp;2.13</ins> | <ins>74.43&nbsp;±&nbsp;3.43</ins> | <ins>53.50&nbsp;±&nbsp;4.74</ins> | **11.97&nbsp;±&nbsp;2.28** | <ins>32.37&nbsp;±&nbsp;4.69</ins> |
| NICE | **88.33&nbsp;±&nbsp;2.09** | **75.03&nbsp;±&nbsp;2.89** | **54.28&nbsp;±&nbsp;3.80** | <ins>11.47&nbsp;±&nbsp;2.47</ins> | **33.00&nbsp;±&nbsp;4.97** |
| EEGITNet | 85.72&nbsp;±&nbsp;2.60 | 69.32&nbsp;±&nbsp;5.36 | 48.08&nbsp;±&nbsp;6.58 | 8.93&nbsp;±&nbsp;2.96 | 27.67&nbsp;±&nbsp;5.43 |
| EEGNetV4 | 84.02&nbsp;±&nbsp;3.94 | 67.65&nbsp;±&nbsp;6.83 | 45.87&nbsp;±&nbsp;7.95 | 7.88&nbsp;±&nbsp;3.02 | 25.27&nbsp;±&nbsp;7.25 |
| EEGConformer | 83.18&nbsp;±&nbsp;3.84 | 63.73&nbsp;±&nbsp;8.10 | 42.75&nbsp;±&nbsp;8.35 | 6.43&nbsp;±&nbsp;2.29 | 21.25&nbsp;±&nbsp;6.59 |
| ShallowNet | 82.05&nbsp;±&nbsp;3.30 | 65.10&nbsp;±&nbsp;5.46 | 43.03&nbsp;±&nbsp;5.53 | 6.72&nbsp;±&nbsp;2.12 | 21.33&nbsp;±&nbsp;5.49 |
| MLP | 81.77&nbsp;±&nbsp;2.24 | 63.70&nbsp;±&nbsp;3.56 | 42.13&nbsp;±&nbsp;4.57 | 6.52&nbsp;±&nbsp;1.13 | 21.23&nbsp;±&nbsp;3.81 |
| B.D. | 84.18&nbsp;±&nbsp;3.15 | 66.37&nbsp;±&nbsp;3.67 | 44.87&nbsp;±&nbsp;4.30 | 8.13&nbsp;±&nbsp;1.88 | 24.83&nbsp;±&nbsp;4.10 |

The names of the encoders in the code are listed in the [retrieval guide](retrieval.md#encoders). To run all of them (8 encoders, 2 modes, 10 subjects and 3 seeds: 480 runs):

```bash
cd Retrieval/
for mode in intra loso; do
  for encoder in ATMS NICE EEGITNet_Encoder EEGNetv4_Encoder EEGConformer_Encoder ShallowFBCSPNet_Encoder Projector MetaEEG; do
    ENCODER=$encoder MODE=$mode bash run.sh
  done
done
```

### THINGS-MEG

Zero-shot retrieval of ATM-S on THINGS-MEG with the same protocol, accuracy in % (each subject: mean over the three seeds; last row: mean ± standard deviation across the 4 subjects). Top-1 and Top-5 are 200-way; chance level is 0.5% and 2.5%. The same numbers are in Table A.8 of the [updated paper (PDF, January 2027)](https://github.com/dongyangli-del/EEG_Image_decode/releases/download/paper-2027-01/ATM-S_paper_updated.pdf).

**Within-subject** (`MODE=intra`)

| ATM-S | 2-way | 4-way | 10-way | Top-1 | Top-5 |
|:--|:--:|:--:|:--:|:--:|:--:|
| Subject 1 | 85.50 | 67.83 | 48.33 | 8.67 | 25.17 |
| Subject 2 | 97.00 | 90.83 | 78.17 | 30.00 | 63.00 |
| Subject 3 | 96.33 | 85.83 | 73.00 | 22.50 | 51.50 |
| Subject 4 | 84.83 | 65.67 | 47.67 | 8.67 | 23.67 |
| **Mean ± SD** | **90.92&nbsp;±&nbsp;6.65** | **77.54&nbsp;±&nbsp;12.66** | **61.79&nbsp;±&nbsp;16.07** | **17.46&nbsp;±&nbsp;10.60** | **40.83&nbsp;±&nbsp;19.54** |

**Cross-subject**, leave-one-subject-out (`MODE=loso`)

| ATM-S | 2-way | 4-way | 10-way | Top-1 | Top-5 |
|:--|:--:|:--:|:--:|:--:|:--:|
| Subject 1 | 66.33 | 45.17 | 21.67 | 0.83 | 7.83 |
| Subject 2 | 73.33 | 52.17 | 32.50 | 2.33 | 10.50 |
| Subject 3 | 71.83 | 47.83 | 25.50 | 2.33 | 8.00 |
| Subject 4 | 65.50 | 42.00 | 23.17 | 3.33 | 9.50 |
| **Mean ± SD** | **69.25&nbsp;±&nbsp;3.91** | **46.79&nbsp;±&nbsp;4.30** | **25.71&nbsp;±&nbsp;4.79** | **2.21&nbsp;±&nbsp;1.03** | **8.96&nbsp;±&nbsp;1.27** |

```bash
cd Retrieval/
DATASET=things-meg bash run.sh
DATASET=things-meg MODE=loso bash run.sh
```

The data must be z-scored first, see [Data](data.md#things-meg). THINGS-MEG shows each training image once, so there are no repetitions to average in training. The responses to a test image are averaged over its 12 repetitions.

## Numbers in the paper

Tables A.7 and A.8 of the [updated paper](https://github.com/dongyangli-del/EEG_Image_decode/releases/download/paper-2027-01/ATM-S_paper_updated.pdf) were produced with the code on `main`. The other retrieval results of the paper (arXiv / NeurIPS 2024) were produced with the code under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024), without a validation set. The paper states how those numbers were obtained (Sec. 3.2):

> We take the highest test accuracy in the evaluation process as the statistical result.

They are not directly comparable with results of the protocol above.
