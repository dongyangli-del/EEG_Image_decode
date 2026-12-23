"""Average the final retrieval metrics over seeds and subjects.

Every training run writes a ``final_metrics.json`` (see
``retrieval_engine.save_final_metrics``): the test accuracies of the one model
that was selected on the validation loss, together with the seed, subject,
encoder and mode of the run. This script collects these files and reports, for
each encoder and mode:

  1. per subject: the mean over the seeds of that subject;
  2. across subjects: the mean and the standard deviation of the per-subject
     means from step 1.

Standard deviation: by default the *sample* standard deviation (``--ddof 1``,
n - 1 in the denominator). ``--ddof 0`` gives the *population* standard
deviation (n in the denominator). The choice is printed above the tables and
stored in the ``std_type`` column of both CSV files. A standard deviation needs
at least two values; with one value it is reported as n/a (empty in the CSV).

The per-subject table also gives the standard deviation across the seeds of
each subject (same ``--ddof``). In joint mode one model is tested on all
subjects together, so there is a single unit named ``joint``: the spread across
seeds is in the per-subject table, the spread across subjects is n/a.

Accuracies are stored as fractions in the JSON files and reported in percent
here (``unit`` column of the CSV files).

Example:

  SEEDS="0 1 2 3 4" bash run.sh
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

FINAL_METRICS_FILENAME = 'final_metrics.json'   # as in retrieval_engine.py
REQUIRED_KEYS = ('encoder', 'mode', 'subject', 'seed', 'metrics')
# Column order of the tables; metrics not listed here follow in alphabetical order
METRIC_ORDER = ['top1_200way', 'top5_200way', 'top1_2way', 'top1_4way', 'top1_10way',
                'top1_50way', 'top1_100way', 'top5_50way', 'top5_100way']
SUMMARY_CSV = 'aggregate_summary.csv'
PER_SUBJECT_CSV = 'aggregate_per_subject.csv'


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


def find_runs(results_dir):
    """Load every ``final_metrics.json`` below ``results_dir``.

    Returns:
        List of run dicts (the JSON content plus ``_path`` and ``_mtime``).
        Files that cannot be read or lack a required key are skipped with a
        warning.
    """
    runs = []
    for root, _dirs, files in os.walk(results_dir):
        if FINAL_METRICS_FILENAME not in files:
            continue
        path = os.path.join(root, FINAL_METRICS_FILENAME)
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


def aggregate(runs, metrics, ddof):
    """Average over seeds per subject, then over subjects per encoder and mode.

    Returns:
        (summary_rows, subject_rows): lists of dicts. Each has the identifying
        fields and, per metric, ``(mean, std)`` in percent under ``stats``.
    """
    groups = defaultdict(lambda: defaultdict(list))      # (encoder, mode) -> subject -> runs
    for run in runs:
        groups[(run['encoder'], run['mode'])][run['subject']].append(run)

    summary_rows, subject_rows = [], []
    for (encoder, mode) in sorted(groups):
        by_subject = groups[(encoder, mode)]
        group_runs = [run for subject_runs in by_subject.values() for run in subject_runs]

        seed_sets = {sub: sorted(run['seed'] for run in subject_runs)
                     for sub, subject_runs in by_subject.items()}
        if len({tuple(seeds) for seeds in seed_sets.values()}) > 1:
            listing = '; '.join(f"{sub}: {' '.join(map(str, seed_sets[sub]))}"
                                for sub in sorted(seed_sets))
            warn(f"{encoder} / {mode}: the subjects do not have the same seeds ({listing})")
        if describe(run.get('selected_model') for run in group_runs) == 'mixed':
            warn(f"{encoder} / {mode}: runs with different model selection are averaged together")
        n_test_selected = sum(run.get('val_loss_source') == 'test' for run in group_runs)
        if n_test_selected:
            warn(f"{encoder} / {mode}: {n_test_selected} run(s) had no validation split and "
                 f"selected the model on the test loss")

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
                'seeds': ' '.join(str(run['seed']) for run in subject_runs),
                'stats': stats,
            })

        n_seeds = sorted({len(seeds) for seeds in seed_sets.values()})
        summary_rows.append({
            'encoder': encoder, 'mode': mode,
            'n_subjects': len(by_subject),
            'n_seeds': str(n_seeds[0]) if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]}",
            'selected_model': describe(run.get('selected_model') for run in group_runs),
            'val_loss_source': describe(run.get('val_loss_source') for run in group_runs),
            # step 2: over the per-subject means
            'stats': {metric: mean_std(subject_means[metric], ddof) for metric in metrics},
        })
    return summary_rows, subject_rows


def format_stat(stat):
    mean, std = stat
    return f"{mean:.2f} ± " + ("n/a" if std is None else f"{std:.2f}")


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


def build_parser():
    p = argparse.ArgumentParser(
        description='Average final_metrics.json files over seeds, then over subjects.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--results_dir', type=str, default='./outputs/retrieval',
                   help='Folder that is searched recursively for final_metrics.json '
                        '(the OUTPUT_DIR of run.sh)')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Folder for the two CSV files; --results_dir when omitted')
    p.add_argument('--ddof', type=int, choices=[0, 1], default=1,
                   help='Standard deviation: 1 = sample (divides by n-1), '
                        '0 = population (divides by n)')
    return p


def main():
    args = build_parser().parse_args()
    out_dir = args.out_dir or args.results_dir

    runs = find_runs(args.results_dir)
    if not runs:
        sys.exit(f"No usable {FINAL_METRICS_FILENAME} found below {args.results_dir}")
    runs = drop_repeated_runs(runs)
    metrics = metric_names(runs)
    if not metrics:
        sys.exit("The runs have no metric in common")
    summary_rows, subject_rows = aggregate(runs, metrics, args.ddof)

    print(f"{len(runs)} runs from {args.results_dir}")
    print("Accuracies in percent. Each subject is first averaged over its seeds; the summary")
    print("then gives the mean and the standard deviation of these per-subject means.")
    print(f"Standard deviation: {std_name(args.ddof, long=True)}; "
          f"n/a with fewer than two values.")

    summary_columns = ['encoder', 'mode', 'n_subjects', 'n_seeds', 'selected_model']
    subject_columns = ['encoder', 'mode', 'subject', 'seeds']
    print_table("Summary: mean ± std across subjects",
                summary_columns, summary_rows, metrics)
    print_table("Per subject: mean ± std across seeds",
                subject_columns, subject_rows, metrics)
    print()

    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, SUMMARY_CSV),
              summary_columns + ['val_loss_source'], summary_rows, metrics,
              'std_across_subjects', args.ddof)
    write_csv(os.path.join(out_dir, PER_SUBJECT_CSV),
              ['encoder', 'mode', 'subject', 'n_seeds', 'seeds'], subject_rows, metrics,
              'std_across_seeds', args.ddof)


if __name__ == '__main__':
    main()
