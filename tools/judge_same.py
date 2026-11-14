"""Knowledge base on the dataset MLF was trained on (Section 5.4, first result).

Knowledge base = the dataset's own training comments, encoded by the trained
MLF (vector z), with their labels. For a comment, p = MLF's class
probabilities and s = the label share of its K = 10 most similar
knowledge-base comments (cosine similarity); the answer is
argmax((1 - mu) p + mu s), Eq. (9). mu runs from 0 to 1 in steps of 0.1 and is
chosen by 5-fold x 20 cross-validation inside the validation set. Test set:
scored once with mu chosen on the whole validation set; it never enters the
knowledge base.

Reported (validation, mean of 3 seeds): the change in Macro-F1 with the
knowledge base, the same with shuffled labels, the same with the neighbours
carrying MLF's own predictions instead of the labels, how often the
neighbours' majority label equals MLF's prediction, and MLF's training
accuracy. Test: Macro-F1 without and with the knowledge base.

  python -m tools.judge_same --fusion runs --chn runs --out results/same_dataset
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf.common import DATASETS, ROOT, load_splits  # noqa: E402
from tools.judge_cross import K, MARGIN, cv_gain, f1, mixed, pick, share  # noqa: E402

SEEDS = (42, 43, 44)
NET = Path('qwen3-4b') / 'fusion'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fusion', required=True, help='runs folder of the Table 6 MLF runs')
    ap.add_argument('--chn', required=True, help='runs folder of the Chn runs (may be the same folder)')
    ap.add_argument('--shuffles', type=int, default=20)
    ap.add_argument('--out', default='', help='default: results/same_dataset')
    args = ap.parse_args()
    res = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p  # noqa: E731
    lines, report = [], {'rules': __doc__, 'k': K, 'margin': MARGIN, 'datasets': {}}
    say = lambda s='': (print(s, flush=True), lines.append(s))  # noqa: E731
    say('dataset | net alone val | + KB | shuffled | own preds | checks | KB majority = net (val) | train acc | test: net -> net + KB')
    for d, k_cls in DATASETS.items():
        sp = load_splits(d)
        y_kb, y_val, y_test = sp['train'][1], sp['val'][1], sp['test'][1]
        root = res(args.chn if d == 'Chn' else args.fusion)
        r = {key: [] for key in ('base_val', 'kb', 'shuf', 'own', 'agree', 'train_acc', 'test_net', 'test_kb', 'lam')}
        for seed in SEEDS:
            z = np.load(root / NET / f'seed{seed}' / d / 'outputs.npz')
            assert (z['y_train'] == y_kb).all() and (z['y_val'] == y_val).all() and (z['y_test'] == y_test).all()
            p, vkb, vv = z['prob_val'].astype(np.float64), z['vec_train'], z['vec_val']
            s = share(vv, vkb, y_kb, k_cls)
            own = z['prob_train'].argmax(1)
            r['base_val'].append(f1(y_val, p.argmax(1), k_cls))
            r['kb'].append(cv_gain(p, s, y_val, k_cls))
            r['own'].append(cv_gain(p, share(vv, vkb, own, k_cls), y_val, k_cls))
            r['shuf'].append(float(np.mean([
                cv_gain(p, share(vv, vkb, y_kb[np.random.default_rng(1000 + j).permutation(len(y_kb))], k_cls),
                        y_val, k_cls, reps=4) for j in range(args.shuffles)])))
            r['agree'].append(float((s.argmax(1) == p.argmax(1)).mean()))
            r['train_acc'].append(float((own == y_kb).mean()))
            lam = pick(p, s, y_val, k_cls)
            st = share(z['vec_test'], vkb, y_kb, k_cls)
            r['lam'].append(float(lam))
            r['test_net'].append(f1(y_test, z['prob_test'].argmax(1), k_cls))
            r['test_kb'].append(f1(y_test, mixed(z['prob_test'], st, lam), k_cls))
        m = {key: float(np.mean(v)) for key, v in r.items() if key != 'lam'}
        checks = {'1': m['kb'] >= MARGIN, '2': m['kb'] > m['shuf'], '3': m['kb'] > m['own']}
        m.update(lam=r['lam'], checks=checks, passes=all(checks.values()))
        report['datasets'][d] = m
        say(f'{d:7} | {m["base_val"]:.4f} | {m["kb"]:+.2f} | {m["shuf"]:+.2f} | {m["own"]:+.2f} | '
            + ' '.join(f'{c}{"Y" if v else "-"}' for c, v in checks.items())
            + f' {"PASS" if m["passes"] else "FAIL"} | {m["agree"]:.1%} | {m["train_acc"]:.3f} | '
              f'{m["test_net"]:.4f} -> {m["test_kb"]:.4f} (lam {r["lam"]})')
    gains = [v['kb'] for v in report['datasets'].values()]
    say(f'\nmean + KB over 6 datasets: {np.mean(gains):+.2f} points (validation)')
    out = res(args.out) if args.out else ROOT / 'results' / 'same_dataset'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'judge.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    (out / 'judge.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'saved {out / "judge.txt"}')


if __name__ == '__main__':
    sys.exit(main())
