"""Reconstruct Chapter 15's paired transitions without loading the model or raw replies."""

import csv
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data' / 'mini-live.csv'


def main():
    groups = {(e, t): Counter() for e in ('none', 'high') for t in ('answer', 'decline')}
    seen = set()
    with DATA.open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['effort'], row['task'], int(row['item'])
            if key in seen or not 0 <= key[2] < 16:
                raise ValueError(f'Duplicate or invalid input: {key}')
            seen.add(key)
            counts = groups[key[:2]]
            a, b = int(row['same_edit']), int(row['separate_edit'])
            counts.update(inputs=1, same=a, separate=b, decisions=a != b,
                          sequences=int(row['token_sequence_diff']),
                          replies=int(row['visible_reply_diff']),
                          labels=row['same_label'] != row['separate_label'],
                          stock_replays=int(row['stock_replay_equal']))
            for arm in ('same', 'separate'):
                if row[arm + '_label'] != row['stock_label']:
                    print(key, arm, 'vs stock:', row['stock_label'], '->', row[arm + '_label'])
    if len(seen) != 64:
        raise ValueError(f'Incomplete panel: {len(seen)} of 64')
    fields = ('inputs', 'same', 'separate', 'decisions', 'sequences', 'replies', 'labels', 'stock_replays')
    print('effort task', *fields)
    for group, counts in groups.items():
        print(*group, *(counts[field] for field in fields))
    print('all all', *(sum(c[field] for c in groups.values()) for field in fields))


if __name__ == '__main__':
    main()
