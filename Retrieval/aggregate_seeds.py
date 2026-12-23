"""Average the final retrieval metrics over seeds and subjects.

Default evaluation protocol of this repository: the model of each run is
selected on a validation set, and the test results are averaged over three
seeds. ``run.sh`` calls this script when its seeds are done.

Every training run writes a ``final_metrics_<mode>.json`` (see
``retrieval_engine.save_final_metrics``): the test accuracies of the one model
that was selected, together with the seed, subject, encoder and mode of the
run. This script collects these files and reports, for each encoder and mode:

  1. per subject: the mean over the seeds of that subject;
  2. across subjects: the mean and the standard deviation of the per-subject
     means from step 1.

Standard deviation: by default the *sample* standard deviation (``--ddof 1``,
n - 1 in the denominator). ``--ddof 0`` gives the *population* standard
deviation (n in the denominator). The choice is printed above the tables,
stored in the ``std_type`` column of both CSV files and written into the
Markdown and LaTeX files. A standard deviation needs at least two values; with
one value it is reported as n/a (empty in the CSV, ``--`` in the two table files).

The per-subject table also gives the standard deviation across the seeds of
each subject (same ``--ddof``). In joint mode one model is tested on all
subjects together, so there is a single unit named ``joint``: the spread across
seeds is in the per-subject table, the spread across subjects is n/a.

Accuracies are stored as fractions in the JSON files and reported in percent.

A notice is printed above the summary table, and written into the Markdown and
LaTeX files, when the results depart from the default protocol: a run did not
select its model on a validation set, the number of seeds is not three, or a
subject lacks some of the seeds.

Files written to ``--out_dir``:

  aggregate_summary.csv      one row per encoder and mode
  aggregate_per_subject.csv  one row per encoder, mode and subject
  aggregate_table.md         Markdown tables, to paste into a README
  aggregate_table.tex        LaTeX table rows, to paste into a tabular

The Markdown and LaTeX tables have the rows and columns of the retrieval table
of the paper: one block per mode (within-subject, then cross-subject), the
methods in the order of ``PAPER_METHODS``, the columns of ``PAPER_COLUMNS``,
each cell ``mean ± std`` with two decimals. A cell without results is ``--``.

Example:

  bash run.sh                                               # seeds 0 1 2, then this script
  python aggregate_seeds.py --results_dir ./outputs/retrieval

Only the Python standard library is needed.
"""

import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

FINAL_METRICS_PREFIX = 'final_metrics'          # final_metrics_<mode>.json, see retrieval_engine
REQUIRED_KEYS = ('encoder', 'mode', 'subject', 'seed', 'metrics')
PROTOCOL_N_SEEDS = 3                            # seeds of the default evaluation protocol
PROTOCOL = f"model selected on the validation set, average over {PROTOCOL_N_SEEDS} seeds"
# Column order of the text tables; metrics not listed here follow in alphabetical order
METRIC_ORDER = ['top1_200way', 'top5_200way', 'top1_2way', 'top1_4way', 'top1_10way',
                'top1_50way', 'top1_100way', 'top5_50way', 'top5_100way']

# Rows, columns and blocks of the Markdown and LaTeX tables, as in the paper
PAPER_METHODS = [   # (encoder_type, name in the paper), in the row order of the paper
    ('EEGITNet_Encoder', 'EEGITNet'),
    ('EEGConformer_Encoder', 'EEGConformer'),
    ('ShallowFBCSPNet_Encoder', 'ShallowNet'),
    ('EEGNetv4_Encoder', 'EEGNetV4'),
    ('MetaEEG', 'B.D.'),
    ('NICE', 'NICE'),
    ('Projector', 'MLP'),
    ('ATMS', 'ATM-S'),
    ('ATM_E', 'ATM-E'),
]
PAPER_COLUMNS = [   # (metric, column header)
    ('top1_2way', '2-way'),
    ('top1_4way', '4-way'),
    ('top1_10way', '10-way'),
    ('top1_200way', '200-way Top-1'),
    ('top5_200way', '200-way Top-5'),
]
PAPER_MODES = [     # (mode, title of the block); always in the tables
    ('intra', 'Within-subject'),
    ('loso', 'Cross-subject, leave one subject out'),
]
EXTRA_MODE_TITLES = {'joint': 'Joint training on all subjects'}   # only when present
MODE_NOTES = {
    'joint': "One model is tested on all subjects together, so there is no standard deviation "
             "across subjects. The one across seeds is in aggregate_per_subject.csv.",
}
MISSING = '--'

SUMMARY_CSV = 'aggregate_summary.csv'
PER_SUBJECT_CSV = 'aggregate_per_subject.csv'
MARKDOWN_TABLE = 'aggregate_table.md'
LATEX_TABLE = 'aggregate_table.tex'


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def std_name(ddof, long=False):
    """Name of the standard deviation that ``--ddof`` selects."""
    if ddof == 1:
        return "sample (ddof=1" + (", n-1 in the denominator)" if long else ")")
    return "population (ddof=0" + (", n in the denominator)" if long else ")")


def mean_std(values, ddof):
    """Mean and standard deviation of a list of numbers.

    Args:
        values: at least one number.
        ddof: 1 for the sample standard deviation (divides by n - 1), 0 for the
            population standard deviation (divides by n).

    Returns:
        (mean, std). ``std`` is None when there are fewer than two values.
    """
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None
    std = statistics.stdev(values) if ddof == 1 else statistics.pstdev(values)
    return mean, std


def join(values):
    return ' '.join(str(v) for v in values)


def find_runs(results_dir):
    """Load every ``final_metrics_<mode>.json`` below ``results_dir``.

    Returns:
        List of run dicts (the JSON content plus ``_path`` and ``_mtime``).
        Files that cannot be read or lack a required key are skipped with a
        warning.
    """
    runs = []
    paths = [os.path.join(root, name)
             for root, _dirs, files in os.walk(results_dir) for name in files
             if name.startswith(FINAL_METRICS_PREFIX) and name.endswith('.json')]
    for path in sorted(paths):
        try:
            with open(path) as f:
                run = json.load(f)
        except (OSError, ValueError) as err:
            warn(f"skipping {path}: {err}")
            continue
        missing = [k for k in REQUIRED_KEYS if not isinstance(run, dict) or run.get(k) is None]
        if missing:
            warn(f"skipping {path}: missing {', '.join(missing)}")
            continue
        if not isinstance(run['metrics'], dict) or not all(
                isinstance(v, (int, float)) for v in run['metrics'].values()):
            warn(f"skipping {path}: 'metrics' is not a dict of numbers")
            continue
        run['_path'] = path
        run['_mtime'] = os.path.getmtime(path)
        runs.append(run)
    return runs


def drop_repeated_runs(runs):
    """Keep one run per (encoder, mode, subject, seed): the one that finished last.

    A seed that was run twice must not count twice in the average over seeds.
    """
    latest = {}
    for run in sorted(runs, key=lambda r: (str(r.get('finished_at') or ''), r['_mtime'])):
        key = (run['encoder'], run['mode'], run['subject'], run['seed'])
        if key in latest:
            warn(f"{key[0]} / {key[1]} / {key[2]} / seed {key[3]} was run more than once; "
                 f"using {run['_path']} and ignoring {latest[key]['_path']}")
        latest[key] = run
    return list(latest.values())


def metric_names(runs):
    """Metrics that every run has, in table order."""
    common = set(runs[0]['metrics'])
    for run in runs[1:]:
        common &= set(run['metrics'])
    dropped = set().union(*(run['metrics'] for run in runs)) - common
    if dropped:
        warn(f"not in every run, left out: {', '.join(sorted(dropped))}")
    ordered = [m for m in METRIC_ORDER if m in common]
    return ordered + sorted(common - set(ordered))


def describe(values):
    """One value as it is, several distinct values as 'mixed'."""
    distinct = sorted({str(v) for v in values})
    return distinct[0] if len(distinct) == 1 else 'mixed'


def protocol_notices(encoder, mode, by_subject, expected_seeds):
    """Ways in which the runs of one encoder and mode depart from the default protocol.

    Args:
        by_subject: subject -> runs of that subject.
        expected_seeds: the seeds every subject should have (``--seeds``), or
            None for all seeds found for this encoder and mode.

    Returns:
        List of sentences, empty when the runs follow the protocol.
    """
    name = f"{encoder} / {mode}"
    runs = [run for subject_runs in by_subject.values() for run in subject_runs]
    notices = []

    # 1. model not selected on a validation set
    last_epoch = sum(run.get('selected_model') != 'best-val-loss' for run in runs)
    on_test = sum(run.get('selected_model') == 'best-val-loss'
                  and run.get('val_loss_source') != 'val' for run in runs)
    if last_epoch or on_test:
        reasons = []
        if last_epoch:
            reasons.append(f"{last_epoch} tested the last epoch (early stopping off)")
        if on_test:
            reasons.append(f"{on_test} selected the model on the test loss (no validation set)")
        notices.append(f"{name}: {last_epoch + on_test} of {len(runs)} runs did not select "
                       f"the model on a validation set: {'; '.join(reasons)}")

    # 2. number of seeds
    found = sorted({run['seed'] for run in runs})
    seeds = sorted(expected_seeds) if expected_seeds is not None else found
    if len(found) != PROTOCOL_N_SEEDS:
        notices.append(f"{name}: {len(found)} seed(s) ({join(found)}) instead of "
                       f"{PROTOCOL_N_SEEDS}")

    # 3. subjects that lack some of the seeds (they are averaged over fewer seeds)
    lacking = {}
    for subject in sorted(by_subject):
        missing = [s for s in seeds if s not in {run['seed'] for run in by_subject[subject]}]
        if missing:
            lacking[subject] = missing
    if lacking:
        if len(lacking) == len(by_subject) and len({tuple(m) for m in lacking.values()}) == 1:
            detail = f"every subject lacks seed(s) {join(next(iter(lacking.values())))}"
        else:
            detail = '; '.join(f"{sub} lacks seed(s) {join(m)}" for sub, m in lacking.items())
        notices.append(f"{name}: incomplete seeds: {detail}")
    return notices


def aggregate(runs, metrics, ddof, expected_seeds=None):
    """Average over seeds per subject, then over subjects per encoder and mode.

    Returns:
        (summary_rows, subject_rows, notices). The rows are dicts with the
        identifying fields and, per metric, ``(mean, std)`` in percent under
        ``stats``. ``notices`` lists the departures from the default protocol.
    """
    groups = defaultdict(lambda: defaultdict(list))      # (encoder, mode) -> subject -> runs
    for run in runs:
        groups[(run['encoder'], run['mode'])][run['subject']].append(run)

    summary_rows, subject_rows, notices = [], [], []
    for (encoder, mode) in sorted(groups):
        by_subject = groups[(encoder, mode)]
        group_runs = [run for subject_runs in by_subject.values() for run in subject_runs]
        notices += protocol_notices(encoder, mode, by_subject, expected_seeds)

        subject_means = defaultdict(list)                # metric -> per-subject means
        for subject in sorted(by_subject):
            subject_runs = sorted(by_subject[subject], key=lambda r: r['seed'])
            stats = {}
            for metric in metrics:
                values = [100.0 * run['metrics'][metric] for run in subject_runs]
                stats[metric] = mean_std(values, ddof)   # step 1: over the seeds
                subject_means[metric].append(stats[metric][0])
            subject_rows.append({
                'encoder': encoder, 'mode': mode, 'subject': subject,
                'n_seeds': len(subject_runs),
                'seeds': join(run['seed'] for run in subject_runs),
                'stats': stats,
            })

        n_seeds = sorted({len(subject_runs) for subject_runs in by_subject.values()})
        summary_rows.append({
            'encoder': encoder, 'mode': mode,
            'n_subjects': len(by_subject),
            'n_seeds': str(n_seeds[0]) if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]}",
            'seeds': join(sorted({run['seed'] for run in group_runs})),
            'selected_model': describe(run.get('selected_model') for run in group_runs),
            'val_loss_source': describe(run.get('val_loss_source') for run in group_runs),
            # step 2: over the per-subject means
            'stats': {metric: mean_std(subject_means[metric], ddof) for metric in metrics},
        })

    # The rows of one block of the paper tables are compared with each other,
    # which needs the same subjects in every row
    for mode in sorted({row['mode'] for row in summary_rows}):
        counts = {row['encoder']: row['n_subjects'] for row in summary_rows if row['mode'] == mode}
        if len(set(counts.values())) > 1:
            listing = ', '.join(f"{enc}: {n}" for enc, n in sorted(counts.items()))
            notices.append(f"{mode}: the number of subjects differs between encoders ({listing})")
    return summary_rows, subject_rows, notices


# ---------------------------------------------------------------------------
# Text tables and CSV
# ---------------------------------------------------------------------------
def format_stat(stat):
    mean, std = stat
    return f"{mean:.2f} ± " + ("n/a" if std is None else f"{std:.2f}")


def print_notices(notices):
    """Print the departures from the default protocol as one conspicuous block."""
    if not notices:
        return
    bar = '!' * 72
    print(f"\n{bar}")
    print("  NOT THE DEFAULT EVALUATION PROTOCOL")
    print(f"  (default: {PROTOCOL})")
    for notice in notices:
        print(f"    - {notice}")
    print(bar)


def print_table(title, columns, rows, metrics):
    """Print rows as an aligned text table; ``columns`` are the identifying fields."""
    header = list(columns) + list(metrics)
    lines = [[str(row[c]) for c in columns] + [format_stat(row['stats'][m]) for m in metrics]
             for row in rows]
    widths = [max(len(header[i]), *(len(line[i]) for line in lines)) for i in range(len(header))]
    print(f"\n{title}")
    print('  '.join(h.ljust(w) for h, w in zip(header, widths)))
    print('  '.join('-' * w for w in widths))
    for line in lines:
        print('  '.join(cell.ljust(w) for cell, w in zip(line, widths)))


def write_csv(path, columns, rows, metrics, std_suffix, ddof):
    """Write rows to a CSV file with ``<metric>_mean`` and ``<metric>_<std_suffix>`` columns."""
    fieldnames = list(columns) + ['unit', 'std_type']
    for metric in metrics:
        fieldnames += [f"{metric}_mean", f"{metric}_{std_suffix}"]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {c: row[c] for c in columns}
            out['unit'] = 'percent'
            out['std_type'] = std_name(ddof)
            for metric in metrics:
                mean, std = row['stats'][metric]
                out[f"{metric}_mean"] = f"{mean:.4f}"
                out[f"{metric}_{std_suffix}"] = '' if std is None else f"{std:.4f}"
            writer.writerow(out)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Markdown and LaTeX tables in the layout of the paper
# ---------------------------------------------------------------------------
def paper_blocks(summary_rows):
    """Blocks and rows of the paper-style tables.

    Returns:
        List of ``(mode, title, rows)``; ``rows`` is a list of
        ``(method name, summary row or None)``. The within-subject and
        cross-subject blocks always list the methods of the paper, with None
        where there are no results. Encoders and modes that the paper table
        does not have are added only when they have results.
    """
    by_key = {(row['encoder'], row['mode']): row for row in summary_rows}
    paper_encoders = [encoder for encoder, _name in PAPER_METHODS]
    paper_modes = [mode for mode, _title in PAPER_MODES]
    other_modes = sorted({row['mode'] for row in summary_rows} - set(paper_modes))

    blocks = []
    for mode in paper_modes + other_modes:
        extra = sorted({row['encoder'] for row in summary_rows
                        if row['mode'] == mode and row['encoder'] not in paper_encoders})
        methods = list(PAPER_METHODS) + [(encoder, encoder) for encoder in extra]
        if mode not in paper_modes:                      # e.g. joint: only what was run
            methods = [(enc, name) for enc, name in methods if (enc, mode) in by_key]
        title = dict(PAPER_MODES).get(mode) or EXTRA_MODE_TITLES.get(mode, mode)
        blocks.append((mode, title, [(name, by_key.get((enc, mode))) for enc, name in methods]))
    return blocks


def paper_cell(row, metric, plus_minus):
    """``mean ± std`` with two decimals; ``--`` for what does not exist."""
    if row is None or metric not in row['stats']:
        return MISSING
    mean, std = row['stats'][metric]
    return f"{mean:.2f} {plus_minus} " + (MISSING if std is None else f"{std:.2f}")


def table_description(summary_rows, ddof, plus_minus):
    """What the numbers of the paper-style tables are, from the runs themselves."""
    seed_sets = sorted({row['seeds'] for row in summary_rows})
    seeds = f"its seeds ({seed_sets[0]})" if len(seed_sets) == 1 else "its seeds"
    lines = [f"Zero-shot retrieval accuracy on the test set, in percent. Each subject is first "
             f"averaged over {seeds}; a cell is the mean {plus_minus} {std_name(ddof)} standard "
             f"deviation of these per-subject means across subjects."]
    if all(row['selected_model'] == 'best-val-loss' and row['val_loss_source'] == 'val'
           for row in summary_rows):
        lines.append("The tested model of each run is the checkpoint with the lowest "
                     "validation loss.")
    lines.append(f"`{MISSING}`: no result.")
    return lines


def write_markdown(path, summary_rows, notices, ddof):
    """Write the paper-style tables as Markdown."""
    out = ["<!-- Generated by aggregate_seeds.py; do not edit the numbers by hand. -->", ""]
    out += [' '.join(table_description(summary_rows, ddof, '±')), ""]
    if notices:
        out.append(f"> **Not the default evaluation protocol** ({PROTOCOL}):")
        out += [f"> - {notice}" for notice in notices]
        out.append("")
    for mode, title, rows in paper_blocks(summary_rows):
        out += [f"**{title}** (`MODE={mode}`)", ""]
        if mode in MODE_NOTES:
            out += [MODE_NOTES[mode], ""]
        out.append('| Method | ' + ' | '.join(header for _m, header in PAPER_COLUMNS) + ' |')
        out.append('|:---|' + ':---:|' * len(PAPER_COLUMNS))
        for name, row in rows:
            cells = [paper_cell(row, metric, '±') for metric, _h in PAPER_COLUMNS]
            out.append(f"| {name} | " + ' | '.join(cells) + ' |')
        out.append("")
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print(f"Saved {path}")


def latex_escape(text):
    return text.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def write_latex(path, summary_rows, notices, ddof):
    """Write the paper-style tables as LaTeX table rows (no tabular environment)."""
    out = ["% Generated by aggregate_seeds.py; do not edit the numbers by hand."]
    out += [f"% {line}" for line in table_description(summary_rows, ddof, '+/-')]
    if notices:
        out.append(f"% NOT THE DEFAULT EVALUATION PROTOCOL ({PROTOCOL}):")
        out += [f"%   - {notice}" for notice in notices]
    out.append("% Columns: Methods & " + ' & '.join(header for _m, header in PAPER_COLUMNS))
    for mode, title, rows in paper_blocks(summary_rows):
        out += ["%", f"% {title} (MODE={mode})"]
        if mode in MODE_NOTES:
            out.append(f"% {MODE_NOTES[mode]}")
        for name, row in rows:
            cells = [paper_cell(row, metric, r'$\pm$') for metric, _h in PAPER_COLUMNS]
            line = f"{latex_escape(name)} & " + ' & '.join(cells) + r" \\"
            if row is not None:
                line += f"  % {row['n_subjects']} subject(s), seeds {row['seeds']}"
            out.append(line)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description='Average the final_metrics_<mode>.json files over seeds, then over subjects.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--results_dir', type=str, default='./outputs/retrieval',
                   help='Folder that is searched recursively for final_metrics_<mode>.json '
                        '(the OUTPUT_DIR of run.sh)')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Folder for the output files; --results_dir when omitted')
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='Average only these seeds, and report a subject that lacks one '
                        'of them. When omitted: all seeds found')
    p.add_argument('--ddof', type=int, choices=[0, 1], default=1,
                   help='Standard deviation: 1 = sample (divides by n-1), '
                        '0 = population (divides by n)')
    return p


def main():
    args = build_parser().parse_args()
    out_dir = args.out_dir or args.results_dir

    runs = find_runs(args.results_dir)
    if args.seeds is not None:
        runs = [run for run in runs if run['seed'] in args.seeds]
    if not runs:
        which = f" for seed(s) {join(args.seeds)}" if args.seeds is not None else ""
        sys.exit(f"No usable {FINAL_METRICS_PREFIX}_<mode>.json{which} found below "
                 f"{args.results_dir}")
    runs = drop_repeated_runs(runs)
    metrics = metric_names(runs)
    if not metrics:
        sys.exit("The runs have no metric in common")
    summary_rows, subject_rows, notices = aggregate(runs, metrics, args.ddof, args.seeds)

    print(f"{len(runs)} runs from {args.results_dir}"
          + (f", seeds {join(args.seeds)}" if args.seeds is not None else ""))
    print("Accuracies in percent. Each subject is first averaged over its seeds; the summary")
    print("then gives the mean and the standard deviation of these per-subject means.")
    print(f"Standard deviation: {std_name(args.ddof, long=True)}; "
          f"n/a with fewer than two values.")
    print_notices(notices)

    summary_columns = ['encoder', 'mode', 'n_subjects', 'n_seeds', 'selected_model']
    subject_columns = ['encoder', 'mode', 'subject', 'seeds']
    print_table("Summary: mean ± std across subjects",
                summary_columns, summary_rows, metrics)
    print_table("Per subject: mean ± std across seeds",
                subject_columns, subject_rows, metrics)
    print()

    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, SUMMARY_CSV),
              summary_columns + ['seeds', 'val_loss_source'], summary_rows, metrics,
              'std_across_subjects', args.ddof)
    write_csv(os.path.join(out_dir, PER_SUBJECT_CSV),
              ['encoder', 'mode', 'subject', 'n_seeds', 'seeds'], subject_rows, metrics,
              'std_across_seeds', args.ddof)
    write_markdown(os.path.join(out_dir, MARKDOWN_TABLE), summary_rows, notices, args.ddof)
    write_latex(os.path.join(out_dir, LATEX_TABLE), summary_rows, notices, args.ddof)


if __name__ == '__main__':
    main()
