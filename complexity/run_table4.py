# -*- coding: utf-8 -*-
"""Corpus complexity of the six datasets (Table 4).

Reads every comment of data/<dataset>/{train,val,test}.tsv, writes one row per
comment to results/complexity/features.csv.gz and the dataset means to
results/complexity/table4.json, and prints Table 4. Empty comments are
skipped. No label is read.

  python complexity/run_table4.py              # all six datasets
  python complexity/run_table4.py --datasets Bili,Douyin
"""
import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from complexity import Complexity, normalize_ws  # noqa: E402

NAMES = ['Chn', 'Chn_all', 'Weibo', 'Waimai', 'Bili', 'Douyin']
ITEMS = ['alpha', 'S_np', 'S_cd', 'S_im', 'S_nw', 'S', 'lambda']
FIELDS = ['dataset', 'split', 'row', 'n_chars', 'n_words', 'n_emo', 'n_abb', 'n_slg', 'n_aln', 'n_clauses',
          'stack', 'lengthen', 'no_end'] + ITEMS


def read_texts(path):
    """Comments of one split, in file order. The first column is the label
    (not used); Bili and Douyin end with an id column."""
    lines = Path(path).read_text(encoding='utf-8').split('\n')
    has_id = lines[0].rstrip('\r').split('\t')[-1] == 'id'
    out = []
    for line in lines[1:]:
        line = line.rstrip('\r')
        if line:
            parts = line.split('\t')
            out.append('\t'.join(parts[1:-1]) if has_id else '\t'.join(parts[1:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(NAMES))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'complexity'))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = Complexity()
    table, t0 = {}, time.time()
    with gzip.open(out / 'features.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        for name in args.datasets.split(','):
            sums, n = {k: 0.0 for k in ITEMS}, 0
            for split in ('train', 'val', 'test'):
                texts = read_texts(ROOT / 'data' / name / f'{split}.tsv')
                for row, r in enumerate(model.score(texts)):
                    if r is None or not normalize_ws(texts[row]):
                        continue
                    w.writerow({'dataset': name, 'split': split, 'row': row, **r})
                    for k in ITEMS:
                        sums[k] += r[k]
                    n += 1
            table[name] = {'N': n, **{k: sums[k] / n for k in ITEMS}}
            print(f'{name:8s} {n} comments  {(time.time() - t0) / 60:.1f} min', flush=True)
    (out / 'table4.json').write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nTable 4 (sorted by lambda(c))')
    print(f'{"dataset":8s} ' + ' '.join(f'{k:>7s}' for k in ITEMS))
    for name in sorted(table, key=lambda d: -table[d]['lambda']):
        print(f'{name:8s} ' + ' '.join(f'{table[name][k]:7.3f}' for k in ITEMS))


if __name__ == '__main__':
    main()
