"""Paired per-subject comparison of exp14 conditions against their controls and references.

Usage (from the repository root):
  .venv/bin/python experiments/exp14_subject_adversary/scripts/paired_comparison.py \
    --out experiments/exp14_subject_adversary/exp14_subject_adversary \
    --reference exp12=experiments/exp12_paired_shared_matrix/full_4pergpu_20ep_20261123_141324 \
    --reference exp13=experiments/exp13_shared_only/exp13_shared_only
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_DIR.parents[1]
PROTOCOL = EXPERIMENT_DIR / 'protocol_v2.json'
RESULTS = EXPERIMENT_DIR / 'results'
sys.path.insert(0, str(REPO_ROOT / 'code'))

from scripts.exp10_shared_matrix import run_experiment as exp10  # noqa: E402

TASK = re.compile(r'^(?P<condition>.+)_f(?P<fold>\d+)_s(?P<seed>\d+)$')
BOOTSTRAP, SEED = 20000, 0


def read_table(root, prefix, protocol=None):
    """One row per (condition, fold, seed, subject) from every finished evaluation."""
    rows = []
    for done in sorted((Path(root) / 'eval').glob('*/done.json')):
        task = done.parent.name
        match = TASK.match(task)
        if match is None:
            raise ValueError(f'{done}: task name does not end with _f<fold>_s<seed>')
        if protocol is not None and json.loads(done.read_text())['task'] != exp10.tasks(protocol)[task]:
            raise ValueError(f'{done}: evaluated task differs from the protocol')
        table = pd.read_csv(done.parent / 'subjects.csv')
        table = table.assign(condition=f'{prefix}{match["condition"]}', fold=int(match['fold']),
                             seed=int(match['seed']))
        rows.append(table[['condition', 'fold', 'seed', 'subject_id', 'top1', 'top10', 'mean_rank', 'windows']])
    if not rows:
        raise ValueError(f'{root}: no evaluated tasks')
    return pd.concat(rows, ignore_index=True)


def paired(left, right, metric):
    """Equal weight per subject over folds evaluated on both sides; a fold cannot be half compared."""
    keys = ['fold', 'seed', 'subject_id']
    shared = sorted(set(zip(left['fold'], left['seed'])) & set(zip(right['fold'], right['seed'])))
    pick = lambda frame: frame[[(f, s) in shared for f, s in zip(frame['fold'], frame['seed'])]]
    both = pick(left).merge(pick(right), on=keys, suffixes=('_left', '_right'), how='outer', indicator=True)
    if both.empty:
        raise ValueError('no fold is evaluated on both sides')
    if (both['_merge'] != 'both').any():
        broken = both.loc[both['_merge'] != 'both', keys].drop_duplicates().to_dict('records')
        raise ValueError(f'folds with a side missing subjects: {broken}')
    delta = 100 * (both[f'{metric}_left'] - both[f'{metric}_right']).to_numpy()
    rng = np.random.default_rng(SEED)
    means = delta[rng.integers(0, len(delta), (BOOTSTRAP, len(delta)))].mean(1)
    p = float(stats.ttest_1samp(delta, 0).pvalue) if len(delta) > 1 and (delta != 0).any() else 1.0
    return dict(subjects=len(delta), folds=sorted({f for f, _ in shared}),
                mean_delta_pp=float(delta.mean()),
                ci95_low=float(np.percentile(means, 2.5)), ci95_high=float(np.percentile(means, 97.5)),
                wins=int((delta > 0).sum()), p_ttest=p), both[keys + [f'{metric}_left', f'{metric}_right']]


def markdown(frame, digits=2):
    def cell(value):
        return f'{value:.{digits}f}' if isinstance(value, float) else str(value)
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |', '|' + '---|' * len(frame.columns)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--out', type=Path, required=True, help='exp14 output directory with eval/')
    parser.add_argument('--reference', action='append', default=[], metavar='NAME=DIR',
                        help='another series with eval/<task>/subjects.csv, named as in the protocol')
    parser.add_argument('--results', type=Path, default=RESULTS)
    args = parser.parse_args()
    protocol = exp10.read_json(args.protocol)
    table = read_table(args.out, '', protocol)
    for reference in args.reference:
        name, _, directory = reference.partition('=')
        table = pd.concat([table, read_table(directory, f'{name}:')], ignore_index=True)
    if table.duplicated(['condition', 'fold', 'seed', 'subject_id']).any():
        raise ValueError('duplicate rows for a condition, fold, seed and subject')
    comparisons, per_subject = [], []
    for spec in protocol['evaluation']['comparisons']:
        left, right = table[table.condition == spec['left']], table[table.condition == spec['right']]
        if left.empty or right.empty:
            continue
        summary, subjects = paired(left, right, 'top10')
        comparisons.append(dict(comparison=f"{spec['left']} - {spec['right']}", role=spec['label'], **summary))
        per_subject.append(subjects.assign(comparison=f"{spec['left']} - {spec['right']}"))
        print(f"{spec['label']:9s} {comparisons[-1]['comparison']}: {summary['mean_delta_pp']:+.2f} pp "
              f"[{summary['ci95_low']:+.2f}; {summary['ci95_high']:+.2f}], {summary['wins']}/{summary['subjects']} wins, "
              f"p={summary['p_ttest']:.3g}, folds={summary['folds']}")
    if not comparisons:
        raise ValueError('no comparison has both sides evaluated')
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / 'paired_comparisons.md').write_text(markdown(pd.DataFrame(comparisons)))
    wide = pd.concat(per_subject, ignore_index=True)
    wide['top10_left'], wide['top10_right'] = 100 * wide['top10_left'], 100 * wide['top10_right']
    wide = wide.rename(columns={'comparison': 'Сравнение', 'fold': 'Фолд', 'seed': 'Сид', 'subject_id': 'Участник',
                                'top10_left': 'Top-10 слева, %', 'top10_right': 'Top-10 справа, %'})
    wide['Разность, пп'] = wide['Top-10 слева, %'] - wide['Top-10 справа, %']
    (args.results / 'paired_top10_per_subject.md').write_text(markdown(wide))
    print(markdown(pd.DataFrame(comparisons)))


if __name__ == '__main__':
    main()
