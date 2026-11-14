"""Knowledge base on a new dataset (Section 5.4, Table 9).

MLF is trained on one dataset (the training dataset) and never sees a label
of the new dataset. The knowledge base is the new dataset's training set: its
comments, encoded by that MLF, with their labels. For a comment, p = MLF's
class probabilities and s = the label share of its K = 10 most similar
knowledge-base comments (cosine similarity); the answer is
argmax((1 - mu) p + mu s), Eq. (9). mu is the only setting, chosen on the new
dataset's validation set by 5-fold x 20 cross-validation.

Rules (validation of the new dataset, mean over seeds), fixed before the runs:
  1  the knowledge base adds at least +1.0 Macro-F1 point over MLF alone
  2  and beats the same knowledge base with shuffled labels
  3  and beats the same neighbours carrying MLF's own predictions instead of
     the verified labels
Only when all three hold is the test set scored, once.

  python -m tools.judge_cross --runs runs --target Chn --out results/cross_Chn
  (--target Bili, Douyin or Amazon in the same way)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf.common import ALL as DATASETS, ROOT, load_splits, metrics  # noqa: E402

# new dataset -> training datasets and the Table 6 reference points (test Macro-F1, 3-seed means)
SETUPS = {'Chn': (('Weibo', 'Waimai'), {'MacBERT (best comparison model)': 0.9341, 'MLF trained on Chn': 0.9380}),
          'Douyin': (('Bili', 'Amazon'), {'ERNIE-MCBMA (best comparison model)': 0.7865, 'MLF trained on Douyin': 0.8208}),
          'Bili': (('Douyin', 'Amazon'), {'ERNIE-MCBMA (best comparison model)': 0.7525, 'MLF trained on Bili': 0.8076}),
          'Amazon': (('Bili', 'Douyin'), {})}
SEEDS = (42, 43, 44)
K = 10
LAMS = np.round(np.arange(0, 1.01, 0.1), 2)
MARGIN = 1.0


def f1(y, p, k):
    return metrics(y, p, k)['macro_f1']


def share(vec_q, vec_kb, lab_kb, k_cls):
    q = vec_q.astype(np.float32)
    b = vec_kb.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    idx = np.argsort(-(q @ b.T), axis=1, kind='stable')[:, :K]
    return np.stack([(lab_kb[idx] == c).mean(1) for c in range(k_cls)], 1)


def mixed(p, s, lam):
    return ((1 - lam) * p + lam * s).argmax(1)


def pick(p, s, y, k_cls):
    return max(LAMS, key=lambda l: (round(f1(y, mixed(p, s, l), k_cls), 6), -l))


def cv_gain(p, s, y, k_cls, reps=20):
    rng, g = np.random.default_rng(0), []
    base = f1(y, p.argmax(1), k_cls)
    for _ in range(reps):
        order, out = rng.permutation(len(y)), np.empty(len(y), int)
        for fold in np.array_split(order, 5):
            rest = np.setdiff1d(order, fold)
            out[fold] = mixed(p[fold], s[fold], pick(p[rest], s[rest], y[rest], k_cls))
        g.append(f1(y, out, k_cls) - base)
    return 100 * float(np.mean(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--target', default='Chn', choices=list(SETUPS))
    ap.add_argument('--limit', type=int, default=0, help='smoke tests only')
    ap.add_argument('--shuffles', type=int, default=20)
    ap.add_argument('--out', default='', help='default: results/cross_<target>')
    args = ap.parse_args()
    TARGET = args.target
    SOURCES, TABLE8 = SETUPS[TARGET]
    k_cls = DATASETS[TARGET]
    splits = load_splits(TARGET, args.limit)
    y_kb, y_val, y_test = splits['train'][1], splits['val'][1], splits['test'][1]
    root = ROOT / args.runs
    lines, report = [], {'target': TARGET, 'k': K, 'margin': MARGIN, 'rules': __doc__, 'backbones': {}}
    say = lambda s='': (print(s), lines.append(s))  # noqa: E731

    for backbone in sorted(p.name for p in root.iterdir() if p.is_dir()):
        say(f'\n== {backbone}')
        per_source = {}
        for src in SOURCES:
            files = [root / backbone / 'fusion' / f'seed{s}' / src / f'cross_{TARGET}.npz' for s in SEEDS]
            files = [f for f in files if f.exists()]
            if not files:
                continue
            r = {'seeds': len(files), 'base_val': [], 'kb': [], 'shuf': [], 'nolabel': [], 'kb_alone_val': []}
            for f in files:
                z = np.load(f)
                p, vkb, vv = z['prob_val'].astype(np.float64), z['vec_train'], z['vec_val']
                own = z['prob_train'].argmax(1)
                s = share(vv, vkb, y_kb, k_cls)
                r['base_val'].append(f1(y_val, p.argmax(1), k_cls))
                r['kb_alone_val'].append(f1(y_val, s.argmax(1), k_cls))
                r['kb'].append(cv_gain(p, s, y_val, k_cls))
                r['nolabel'].append(cv_gain(p, share(vv, vkb, own, k_cls), y_val, k_cls))
                r['shuf'].append(float(np.mean([
                    cv_gain(p, share(vv, vkb, y_kb[np.random.default_rng(1000 + j).permutation(len(y_kb))], k_cls),
                            y_val, k_cls, reps=4) for j in range(args.shuffles)])))
            m = {key: float(np.mean(v)) for key, v in r.items() if isinstance(v, list)}
            rules = {'1': m['kb'] >= MARGIN, '2': m['kb'] > m['shuf'], '3': m['kb'] > m['nolabel']}
            m.update(seeds=r['seeds'], rules=rules, passes=all(rules.values()))
            per_source[src] = m
            say(f'  {src} -> {TARGET} ({r["seeds"]} seeds): network alone val {m["base_val"]:.4f} | '
                f'KB vote alone {m["kb_alone_val"]:.4f} | + KB {m["kb"]:+.2f} | shuffled labels {m["shuf"]:+.2f} | '
                f'own predictions {m["nolabel"]:+.2f} | rules '
                + ' '.join(f'{k} {"Y" if v else "-"}' for k, v in rules.items())
                + f' -> {"PASS" if m["passes"] else "FAIL"}')
        if not per_source:
            continue
        best = max(per_source, key=lambda s: per_source[s]['base_val'] + per_source[s]['kb'] / 100)
        say(f'  source chosen on validation: {best}')
        res = {'sources': per_source, 'chosen': best}
        if per_source[best]['passes']:
            tests, vals = [], []
            for s in SEEDS:
                f = root / backbone / 'fusion' / f'seed{s}' / best / f'cross_{TARGET}.npz'
                if not f.exists():
                    continue
                z = np.load(f)
                sv = share(z['vec_val'], z['vec_train'], y_kb, k_cls)
                st = share(z['vec_test'], z['vec_train'], y_kb, k_cls)
                lam = pick(z['prob_val'].astype(np.float64), sv, y_val, k_cls)
                vals.append(f1(y_val, mixed(z['prob_val'], sv, lam), k_cls))
                tests.append({'lam': float(lam), 'alone': f1(y_test, z['prob_test'].argmax(1), k_cls),
                              'with_kb': f1(y_test, mixed(z['prob_test'], st, lam), k_cls)})
            res['test'] = tests
            say(f'  TEST (reported once): network alone {np.mean([t["alone"] for t in tests]):.4f} | '
                f'with KB {np.mean([t["with_kb"] for t in tests]):.4f} | lam {[t["lam"] for t in tests]}')
            for name, v in TABLE8.items():
                say(f'    Table 6, {name}: {v:.4f}')
        else:
            say('  failed on validation: the test set is not scored')
        report['backbones'][backbone] = res

    out = Path(args.out) if args.out else ROOT / 'results' / f'cross_{TARGET}'
    out.mkdir(exist_ok=True)
    (out / 'judge.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    (out / 'judge.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nsaved {out / "judge.txt"}')


if __name__ == '__main__':
    sys.exit(main())
