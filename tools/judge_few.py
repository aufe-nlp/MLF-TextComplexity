"""Few verified comments: knowledge base vs retraining (Section 5.4, Fig. 7).

A new dataset with only n verified comments (n = 100, 1000; the same comments
for every method, data/few/<dataset>.json made by tools/make_few.py). Three
ways to use them:
  A  knowledge base: MLF trained on the training dataset is not touched; the
     n comments, encoded by it, with their labels, are the knowledge base;
     answer = argmax((1 - mu) p + mu s), Eq. (9), s = label share of the
     K = 10 most similar of the n comments
  B  training from scratch: MLF trained on the n comments only
  C  continued training: the MLF of the training dataset trained further on
     the n comments
Directions: Waimai -> Chn, Amazon -> Bili, Amazon -> Douyin.

Every method makes one choice on the new dataset's validation set: A its mu
(0 to 1 in steps of 0.1), B and C their epoch. The test set is scored once,
for all three, after all runs are done. Also reported: A with the whole
training set as knowledge base (n = all), and MLF trained on the whole
training set (Table 6) when --direct is given.

  python -m tools.judge_few --runs runs_few --direct runs --out results/few
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf.common import ALL, ROOT, load_splits, metrics  # noqa: E402

SOURCE = {'Chn': 'Waimai', 'Bili': 'Amazon', 'Douyin': 'Amazon'}
SEEDS = (42, 43, 44)
SIZES = (100, 1000)
K = 10
LAMS = np.round(np.arange(0, 1.01, 0.1), 2)
SHUFFLES = 20
NET = Path('qwen3-4b') / 'fusion'


def f1(y, pred, k):
    return metrics(y, pred, k)['macro_f1']


def neighbours(q, kb):
    q = q.astype(np.float32)
    b = kb.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return np.argsort(-(q @ b.T), axis=1, kind='stable')[:, :min(K, len(b))]


def share(idx, lab, k):
    return np.stack([(lab[idx] == c).mean(1) for c in range(k)], 1)


def mixed(p, s, lam):
    return ((1 - lam) * p + lam * s).argmax(1)


def kb_scores(pv, pt, iv, it, lab, yv, yt, k):
    """lam chosen on validation; returns (val, test, lam)."""
    sv, st = share(iv, lab, k), share(it, lab, k)
    lam = max(LAMS, key=lambda l: (round(f1(yv, mixed(pv, sv, l), k), 6), -l))
    return f1(yv, mixed(pv, sv, lam), k), f1(yt, mixed(pt, st, lam), k), float(lam)


def few_rows(target, seed, n):
    doc = json.loads((ROOT / 'data' / 'few' / f'{target}.json').read_text(encoding='utf-8'))
    return np.asarray(doc['rows'][str(seed)][str(n)])


def run_metrics(path):
    m = json.loads(path.read_text(encoding='utf-8'))['metrics_no_kb']
    return m['val']['macro_f1'], m['test']['macro_f1']


def mean(xs):
    return float(np.mean(xs)) if xs else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs_few')
    ap.add_argument('--direct', action='append', default=[], help='runs folders with full-data fusion runs')
    ap.add_argument('--targets', default=','.join(SOURCE))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)), help='smoke tests only')
    ap.add_argument('--out', default='', help='default: results/few')
    args = ap.parse_args()
    root = Path(args.runs) if Path(args.runs).is_absolute() else ROOT / args.runs
    seeds = [int(s) for s in args.seeds.split(',')]
    lines, report = [], {'rules': __doc__, 'k': K, 'targets': {}}
    say = lambda s='': (print(s), lines.append(s))  # noqa: E731

    for target in args.targets.split(','):
        src, k = SOURCE[target], ALL[target]
        sp = load_splits(target)
        y_tr, yv, yt = sp['train'][1], sp['val'][1], sp['test'][1]
        say(f'\n== {src} -> {target}  (validation {len(yv)}, test {len(yt)}; Macro-F1, mean of seeds)')
        rows, res = {}, {}
        for n in SIZES + ('all',):
            r = {key: [] for key in ('A', 'A_shuf', 'B', 'C', 'C_kb', 'net', 'lam')}
            for seed in seeds:
                f = root / 'source' / NET / f'seed{seed}' / src / f'cross_{target}.npz'
                if not f.exists():
                    continue
                z = np.load(f)
                pv, pt = z['prob_val'].astype(np.float64), z['prob_test'].astype(np.float64)
                pick = np.arange(len(y_tr)) if n == 'all' else few_rows(target, seed, n)
                kb, lab = z['vec_train'][pick], y_tr[pick]
                iv, it = neighbours(z['vec_val'], kb), neighbours(z['vec_test'], kb)
                v, t, lam = kb_scores(pv, pt, iv, it, lab, yv, yt, k)
                r['A'].append((v, t))
                r['lam'].append(lam)
                r['net'].append((f1(yv, pv.argmax(1), k), f1(yt, pt.argmax(1), k)))
                rng = np.random.default_rng(1000 + seed)
                r['A_shuf'].append(mean([kb_scores(pv, pt, iv, it, rng.permutation(lab), yv, yt, k)[0]
                                         for _ in range(SHUFFLES)]))
                if n == 'all':
                    continue
                for name in ('B', 'C'):
                    d = root / f'{name}{n}' / NET / f'seed{seed}' / target
                    if (d / 'metrics.json').exists():
                        r[name].append(run_metrics(d / 'metrics.json'))
                d = root / f'C{n}' / NET / f'seed{seed}' / target
                if (d / 'outputs.npz').exists():
                    o = np.load(d / 'outputs.npz')
                    assert len(o['y_train']) == n and (o['y_train'] == lab).all()
                    ov, ot = o['prob_val'].astype(np.float64), o['prob_test'].astype(np.float64)
                    r['C_kb'].append(kb_scores(ov, ot, neighbours(o['vec_val'], o['vec_train']),
                                               neighbours(o['vec_test'], o['vec_train']), o['y_train'], yv, yt, k)[:2])
            if not r['A']:
                continue
            m = {name: (mean([a for a, _ in v]), mean([b for _, b in v]), len(v))
                 for name, v in r.items() if name not in ('A_shuf', 'lam') and v}
            m['A_shuf_val'] = mean(r['A_shuf'])
            m['lam'] = r['lam']
            res[str(n)] = m
            rows[n] = m

        say(f'  {"n":>5} | {"source net alone":>16} | {"A: KB":>13} | {"B: new net":>13} | {"C: continued":>13} | '
            f'{"C + KB":>13} | A shuffled (val) | verdict')
        for n, m in rows.items():
            cell = lambda name: f'{m[name][0]:.4f}/{m[name][1]:.4f}' if name in m else f'{"-":>13}'  # noqa: E731
            if n == 'all':
                verdict = 'reference (judge_cross setting)'
            elif 'B' in m and 'C' in m and m['A'][2] == m['B'][2] == m['C'][2]:
                best_val = max(('A', 'B', 'C'), key=lambda x: m[x][0])
                best_test = max(('A', 'B', 'C'), key=lambda x: m[x][1])
                if best_val == best_test == 'A':
                    verdict = 'KB WINS (val and test)'
                else:
                    verdict = f'KB does not win: best on val {best_val}, on test {best_test}'
            else:
                verdict = 'incomplete: B or C runs missing'
            m['verdict'] = verdict
            say(f'  {n:>5} | {cell("net"):>16} | {cell("A")} | {cell("B")} | {cell("C")} | {cell("C_kb")} | '
                f'{m["A_shuf_val"]:>16.4f} | {verdict}')
        say('  (each cell: validation/test; lam of A per seed: '
            + '; '.join(f'n={n} {rows[n]["lam"]}' for n in rows) + ')')
        for d in args.direct:
            d = Path(d) if Path(d).is_absolute() else ROOT / d
            fs = [d / NET / f'seed{s}' / target / 'metrics.json' for s in seeds]
            if all(f.exists() for f in fs):
                sizes = [json.loads(f.read_text(encoding='utf-8'))['sizes'] for f in fs]
                if any(z['train'] != len(y_tr) or z['val'] != len(yv) or z['test'] != len(yt) for z in sizes):
                    say(f'  [{d}] has {target} runs on another split: not used')
                    continue
                v = [run_metrics(f) for f in fs]
                res['direct'] = (mean([a for a, _ in v]), mean([b for _, b in v]), str(d))
                say(f'  trained on all {len(y_tr)} training comments (Table 6 setting): '
                    f'{res["direct"][0]:.4f}/{res["direct"][1]:.4f}  [{d.name}]')
                break
        report['targets'][target] = {'source': src, **res}

    out = Path(args.out) if args.out else ROOT / 'results' / 'few'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'judge.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    (out / 'judge.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nsaved {out / "judge.txt"}')


if __name__ == '__main__':
    sys.exit(main())
