"""The verified comments of the few-comment comparison (Section 5.4, Fig. 7).

For each new dataset (Chn, Bili, Douyin), seed (42, 43, 44) and n (100, 1000)
the n rows are a stratified random sample of the dataset's training set: each
class gets its share of n (largest remainder, at least one row). The 100 rows
of a seed are part of its 1000 rows. Only training labels are read. The files
used in the paper are in data/few/; rerunning this script rebuilds them.

  python -m tools.make_few          -> data/few/<dataset>.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlf.common import load_split  # noqa: E402

TARGETS = ('Chn', 'Bili', 'Douyin')
SEEDS = (42, 43, 44)
SIZES = (100, 1000)
# Stored in every data/few/<dataset>.json, so a rebuild gives identical files.
RULE = ("For each target (Chn, Bili, Douyin), seed (42, 43, 44) and n (100, 1000) the n\n"
        "rows are a stratified random sample of the target's training set: each class\n"
        "gets its share of n (largest remainder, at least one row). The 100 rows of a\n"
        "seed are part of its 1000 rows. Only training labels are read.")


def allocate(counts, n):
    share = counts / counts.sum() * n
    take = np.maximum(np.floor(share).astype(int), 1)
    for c in np.argsort(-(share - np.floor(share)), kind='stable'):
        if take.sum() >= n:
            break
        take[c] += 1
    while take.sum() > n:
        take[np.argmax(take)] -= 1
    return take


def rows_for(y, seed, sizes):
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes])
    rng = np.random.default_rng(seed)
    order = {c: rng.permutation(np.flatnonzero(y == c)) for c in classes}
    out = {}
    for n in sizes:
        take = allocate(counts, n)
        out[str(n)] = sorted(int(i) for c, k in zip(classes, take) for i in order[c][:k])
    return out


def main(targets=TARGETS, seeds=SEEDS, sizes=SIZES, folder=None):
    folder = Path(folder) if folder else ROOT / 'data' / 'few'
    folder.mkdir(parents=True, exist_ok=True)
    for t in targets:
        _, y = load_split(t, 'train')
        rows = {str(s): rows_for(y, s, sizes) for s in seeds}
        for s in rows.values():
            small, big = (set(s[str(n)]) for n in (min(sizes), max(sizes)))
            assert small <= big and all(len(s[str(n)]) == n for n in sizes)
        doc = {'dataset': t, 'rule': RULE,
               'train_sha256': hashlib.sha256((ROOT / 'data' / t / 'train.tsv').read_bytes()).hexdigest(),
               'train_rows': int(len(y)), 'rows': rows,
               'label_counts': {s: {n: np.bincount(y[r[n]]).tolist() for n in r} for s, r in rows.items()}}
        (folder / f'{t}.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
        print(t, 'train', len(y), '| seed 42 label counts', doc['label_counts']['42'])


if __name__ == '__main__':
    sys.exit(main())
