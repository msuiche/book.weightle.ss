"""Chapter 15. Recompute Mini's paired geometry from saved Gram matrices."""
import argparse
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
ARMS = ('unchanged', 'orthogonal', 'same_gate', 'separate_gate', 'coupled')


def fit(train):
    center, high = train.mean(axis=0)
    d = high - center
    r = d / (d @ d)
    residuals = (train - [center, high]).reshape(2 * len(train), -1)
    # Invert the regularized within-class scatter on the sample side.
    scatter = residuals @ residuals.T
    ridge = np.trace(scatter) / (len(scatter) - 2)
    b = d - residuals.T @ np.linalg.solve(scatter + ridge * np.eye(len(scatter)), residuals @ d)
    w = b / (b @ d)
    np.testing.assert_allclose([r @ d, w @ d], 1, atol=1e-10, rtol=0)
    return center, d, r, w


def evaluate(fitted, pair):
    center, d, r, w = fitted
    centered = pair - center
    p, q = centered @ r, centered @ w
    same, separate = p > 0.5, q > 0.5
    record = dict(p_none=p[0], p_high=p[1], q_none=q[0], q_high=q[1],
                  same_hits=int(not same[0]) + int(same[1]),
                  separate_hits=int(not separate[0]) + int(separate[1]))
    # The held-out none row is the target for both rows. It never enters fit or the gates.
    for arm, coeff in zip(ARMS, (np.zeros(2), p, p * same, p * separate, q), strict=True):
        error = pair - pair[0] - coeff[:, None] * d
        record[arm] = np.sum(error * error)
    return record


def summarize(rows):
    base = sum(row['unchanged'] for row in rows)
    delta = np.array([row['same_gate'] - row['separate_gate'] for row in rows])
    return dict(same_hits=sum(row['same_hits'] for row in rows),
                separate_hits=sum(row['separate_hits'] for row in rows),
                wins=int(sum(delta > 0)), losses=int(sum(delta < 0)), ties=int(sum(delta == 0)),
                **{arm: round(100 * (1 - sum(row[arm] for row in rows) / base), 6)
                   for arm in ARMS[1:]})


def save(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='Create a new directory for mini-folds.csv and mini-summary.csv (default: print only).')
    output = parser.parse_args().output_dir
    if output is not None:
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            parser.error(f'{output} already exists; choose a new output directory')
    with (DATA / 'layer9.csv').open() as stream:
        shares = list(csv.DictReader(stream))
    assert len(shares) == 8 and {(s['consumer'], int(s['loop'])) for s in shares} == {
        (c, t) for c in ('Q', 'K', 'V', 'MoE') for t in (2, 3)}
    for s in shares:
        cross = float(s['cross'])
        assert abs(cross + float(s['depth']) - 1) < 1e-9
        assert abs(cross - float(s['previous_block2']) - float(s['previous_block3'])) <= 0.0015
    with np.load(DATA / 'mini-pairs.npz', allow_pickle=False) as archive:
        grams, lengths, visits = archive['gram'], archive['lengths'], archive['visits']
    assert grams.shape == (2, 192, 192) and lengths.shape == (32, 2)
    assert list(visits) == [8, 20, 32]
    items = np.arange(len(lengths))
    print('Length-only midpoint hits:', sum(np.sum((x > lengths[items != i].mean()) == [False, True])
                                              for i, x in enumerate(lengths)), '/ 64')
    detail, summary = [], []
    for pool, gram in zip(('last', 'mean'), grams, strict=True):
        # An isometric representation only: no components are selected or dropped.
        rows = np.linalg.cholesky(gram)
        np.testing.assert_allclose(rows @ rows.T, gram, rtol=1e-10, atol=1e-9)
        sites = rows.reshape(3, 32, 2, -1)
        for src, train in zip(visits, sites, strict=True):
            fits = [fit(train[items != i]) for i in items]
            for dst, test in zip(visits, sites, strict=True):
                key = dict(pool=pool, fit_visit=src, test_visit=dst)
                scores = [evaluate(fits[i], pair) for i, pair in enumerate(test)]
                if output is not None:
                    detail.extend(dict(**key, item=i, **row) for i, row in enumerate(scores))
                summary.append(dict(**key, **summarize(scores)))
    if output is not None:
        save(output / 'mini-folds.csv', detail)
        save(output / 'mini-summary.csv', summary)
    for row in summary:
        if row['fit_visit'] == row['test_visit']:
            print(row)


if __name__ == '__main__':
    main()
