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

The results are in the appendix of the [updated paper (PDF, January 2027)](https://github.com/dongyangli-del/EEG_Image_decode/releases/download/paper-2027-01/ATM-S_paper_updated.pdf):

| Table | Content | Command |
|:--|:--|:--|
| A.7 | THINGS-EEG2, ATM-S and seven baseline encoders | `ENCODER=... MODE=... bash run.sh`, see below |
| A.8 | THINGS-EEG2, ATM-S for each subject | `bash run.sh` and `MODE=loso bash run.sh` |
| A.9 | THINGS-MEG, ATM-S for each subject | `DATASET=things-meg bash run.sh` and `DATASET=things-meg MODE=loso bash run.sh` |

The names of the encoders in the code are listed in the [retrieval guide](retrieval.md#encoders). To run all of them on THINGS-EEG2 (8 encoders, 2 modes, 10 subjects and 3 seeds: 480 runs):

```bash
cd Retrieval/
for mode in intra loso; do
  for encoder in ATMS NICE EEGITNet_Encoder EEGNetv4_Encoder EEGConformer_Encoder ShallowFBCSPNet_Encoder Projector MetaEEG; do
    ENCODER=$encoder MODE=$mode bash run.sh
  done
done
```

The THINGS-MEG data must be z-scored first, see [Data](data.md#things-meg). THINGS-MEG shows each training image once, so there are no repetitions to average in training.

## Numbers in the paper

Tables A.7 to A.9 of the [updated paper](https://github.com/dongyangli-del/EEG_Image_decode/releases/download/paper-2027-01/ATM-S_paper_updated.pdf) were produced with the code on `main`. The other retrieval results of the paper (arXiv / NeurIPS 2024) were produced with the code under the tag [`neurips2024`](https://github.com/dongyangli-del/EEG_Image_decode/tree/neurips2024), without a validation set. The paper states how those numbers were obtained (Sec. 3.2):

> We take the highest test accuracy in the evaluation process as the statistical result.

They are not directly comparable with results of the protocol above.
