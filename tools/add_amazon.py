"""Build the Amazon dataset (Section 5.1.1, Table 2): Chinese product reviews
from the Multilingual Amazon Reviews Corpus (Keung et al., EMNLP 2020) in the
3-class form published as C-MTEB/MultilingualSentiment-classification (1, 3
and 5 stars as negative, neutral and positive). Amazon is used only in the
knowledge-base experiments of Section 5.4.

The corpus is for academic research only (Amazon licence), so it is not
redistributed here: the three parquet files are downloaded from hf-mirror.com
and checked against the SHA-256 recorded below. The result is byte-identical
to the files used in the paper (SHA-256 in data/split_report.json).

Split, seed 20261107:
  train  9000 rows, 3000 per class, from the 120k training rows
  val    900 rows, 300 per class, from the official validation split
  test   the official test split, all 3000 rows
Labels follow this project's order: 0 negative, 1 neutral, 2 positive (the
source file has 0 positive, 1 neutral, 2 negative). Rows whose text is empty
after cleaning are dropped; train rows whose text also occurs in val or test,
and val rows whose text occurs in test, are dropped before sampling.

  pip install pandas pyarrow
  python -m tools.add_amazon
"""
import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlf.common import EMOJI  # noqa: E402

NAME = 'Amazon'
SEED = 20261107
SIZES = {'train': 3000, 'val': 300}          # per class
REPO = 'https://hf-mirror.com/datasets/C-MTEB/MultilingualSentiment-classification/resolve/main/data/'
FILES = {
    'train': ('train-00000-of-00001-20ac4ef76aa53cf4.parquet',
              '4a73f8135ea2a9855965ac4b28f7bc896ca175c6e0a6a9b89c259ba71da2b8d4'),
    'validation': ('validation-00000-of-00001-12a8a6475bc7a758.parquet',
                   '22f37c7f2fd8bd59af627d5457e2d9341afc86c1ceaaf0620f3c78473527c852'),
    'test': ('test-00000-of-00001-0771bb701ec08e34.parquet',
             '0d0cde70cca02753f61f64f66ece94be1c094f57444263f5cac66de8fa31da8a'),
}
TO_OURS = {0: 2, 1: 1, 2: 0}                 # source 0 positive / 2 negative -> ours


def key(text):
    return ''.join(EMOJI.sub('', text).split())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(split, folder):
    name, digest = FILES[split]
    path = folder / name
    if not path.exists() or sha(path) != digest:
        print(f'  downloading {name}', flush=True)
        with urllib.request.urlopen(urllib.request.Request(REPO + name, headers={'User-Agent': 'planb'}),
                                    timeout=120) as r:
            path.write_bytes(r.read())
    if sha(path) != digest:
        raise SystemExit(f'{name}: SHA-256 mismatch')
    import pandas as pd
    frame = pd.read_parquet(path)
    rows = []
    for text, label in zip(frame['text'], frame['label']):
        text = ' '.join(str(text).replace('\t', ' ').split())
        if key(text):
            rows.append((TO_OURS[int(label)], text))
    return rows, len(frame)


def sample(rows, per_class, rng):
    by = {c: [r for r in rows if r[0] == c] for c in range(3)}
    out = []
    for c in range(3):
        if len(by[c]) < per_class:
            raise SystemExit(f'class {c}: only {len(by[c])} rows')
        out += rng.sample(by[c], per_class)
    rng.shuffle(out)
    return out


def write(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write('label\ttext_a\n')
        for label, text in rows:
            f.write(f'{label}\t{text}\n')


def main():
    raw = ROOT / 'cache' / 'amazon_source'
    raw.mkdir(parents=True, exist_ok=True)
    src_train, n_train = fetch('train', raw)
    src_val, n_val = fetch('validation', raw)
    test, n_test = fetch('test', raw)
    test_keys = {key(t) for _, t in test}
    val_pool = [r for r in src_val if key(r[1]) not in test_keys]
    rng = random.Random(SEED)
    val = sample(val_pool, SIZES['val'], rng)
    held = test_keys | {key(t) for _, t in val}
    seen, train_pool = set(), []
    for r in src_train:                      # also drops exact repeats inside train
        k = key(r[1])
        if k in held or k in seen:
            continue
        seen.add(k)
        train_pool.append(r)
    train = sample(train_pool, SIZES['train'], rng)

    out = ROOT / 'data' / NAME
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (('train', train), ('val', val), ('test', test)):
        write(out / f'{split}.tsv', rows)

    report_path = ROOT / 'data' / 'split_report.json'
    raw_report = report_path.read_bytes()
    report = json.loads(raw_report.decode('utf-8'))
    report['datasets'][NAME] = {
        'classes': 3,
        'source': 'Multilingual Amazon Reviews Corpus, Chinese (Keung et al., EMNLP 2020), 3-class version '
                  'C-MTEB/MultilingualSentiment-classification; academic research only, not redistributed',
        'source_files_sha256': {s: d for s, (_, d) in FILES.items()},
        'label_map': 'source 0 positive, 1 neutral, 2 negative -> 0 negative, 1 neutral, 2 positive',
        'sampling': f'seed {SEED}; train {SIZES["train"]} and val {SIZES["val"]} per class; test = official test',
        'original_train_rows': n_train, 'original_val_rows': n_val, 'original_test_rows': n_test,
        'train': len(train), 'val': len(val), 'test': len(test),
        'label_counts': {s: dict(sorted(Counter(r[0] for r in rows).items()))
                         for s, rows in (('train', train), ('val', val), ('test', test))},
        'duplicate_texts_inside_test': len(test) - len(test_keys),
        'sha256': {s: sha(out / f'{s}.tsv') for s in ('train', 'val', 'test')},
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if b'\r\n' in raw_report:
        text = text.replace('\n', '\r\n')
    report_path.write_bytes(text.encode('utf-8'))
    d = report['datasets'][NAME]
    print(f"{NAME}: train {d['train']} val {d['val']} test {d['test']} | label counts {d['label_counts']}")


if __name__ == '__main__':
    sys.exit(main())
