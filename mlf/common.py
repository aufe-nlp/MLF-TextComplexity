"""Shared helpers: data, preprocessing, metrics, file output."""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DATASETS = {'Chn': 2, 'Chn_all': 2, 'Weibo': 2, 'Waimai': 2, 'Bili': 3, 'Douyin': 3}
# Amazon is used only in the knowledge-base experiments of Section 5.4 and is
# built by tools/add_amazon.py; 'all' means the six datasets of Table 6.
EXTRA = {'Amazon': 3}
ALL = {**DATASETS, **EXTRA}

# Unicode emoji are removed before a comment is encoded (bracket emoticons
# such as [赞] are kept as text).
EMOJI = re.compile(
    '[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F'
    '\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F'
    '\U0001FA70-\U0001FAFF\U00002702-\U000027B0]+')


def clean(text):
    text = re.sub(r'\s+', ' ', str(text)).strip()
    return EMOJI.sub('', text)


def load_split(dataset, split):
    path = DATA / dataset / f'{split}.tsv'
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
    texts = [clean(r['text_a']) for r in rows]
    labels = np.array([int(r['label']) for r in rows], dtype=np.int64)
    # Empty-after-cleaning rows are kept so every test row is scored; the
    # model sees a single space for them.
    texts = [t if t else ' ' for t in texts]
    return texts, labels


def load_splits(dataset, limit=0):
    """train/val/test of one dataset. With limit (smoke tests only) every
    split keeps the same random subset in every module."""
    splits = {s: load_split(dataset, s) for s in ('train', 'val', 'test')}
    if limit:
        rng = np.random.default_rng(0)
        for s, (t, y) in list(splits.items()):
            keep = np.sort(rng.permutation(len(t))[:limit])
            splits[s] = ([t[i] for i in keep], y[keep])
    return splits


def metrics(y, pred, classes):
    y, pred = np.asarray(y), np.asarray(pred)
    f1s, supports = [], []
    for c in range(classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        supports.append(int((y == c).sum()))
    acc = float((y == pred).mean())
    macro = float(np.mean(f1s))
    weighted = float(np.dot(f1s, supports) / max(1, sum(supports)))
    return {'acc': acc, 'macro_f1': macro, 'weighted_f1': weighted, 'n': int(len(y))}


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)
