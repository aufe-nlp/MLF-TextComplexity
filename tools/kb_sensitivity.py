"""Settings of the knowledge base on a new dataset (Section 5.4, Fig. 8).

Directions: Waimai -> Chn, Amazon -> Bili, Amazon -> Douyin (MLF trained on
the training dataset never sees a label of the new dataset). Everything is on
the new dataset's validation set, mean of 3 seeds, Macro-F1:
  A  K = 1, 5, 10, 20, 50 neighbours (mu chosen by 5-fold x 20
     cross-validation as in judge_cross.py); change over MLF alone
  B  mu fixed at 0, 0.1, ..., 1.0 with K = 10 (no choosing); Macro-F1 x 100
  C  knowledge-base size: a stratified 10%, 25%, 50%, 100% of the training
     comments (K = 10, mu cross-validated; 5 draws per size)
  D  wrong labels in the knowledge base: 0%, 10%, 20%, 30%, 50% of its labels
     replaced by another class at random (K = 10, mu cross-validated;
     5 draws per rate); MLF's own answer is untouched
The method itself (K = 10, mu chosen on validation) was fixed before these
numbers were seen.

  python -m tools.kb_sensitivity --runs runs_few/source --out results/sensitivity
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlf.common import ALL, ROOT, load_splits  # noqa: E402
from tools.judge_cross import LAMS, f1, mixed, pick  # noqa: E402

PAIRS = (('Waimai', 'Chn'), ('Amazon', 'Bili'), ('Amazon', 'Douyin'))
SEEDS = (42, 43, 44)
KS = (1, 5, 10, 20, 50)
SIZES = (0.10, 0.25, 0.50, 1.00)
NOISE = (0.0, 0.1, 0.2, 0.3, 0.5)
DRAWS = 5
NET = Path('qwen3-4b') / 'fusion'


def unit(v):
    v = v.astype(np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def order(q, kb, kmax):
    return np.argsort(-(unit(q) @ unit(kb).T), axis=1, kind='stable')[:, :kmax]


def share(idx, lab, k, k_cls):
    i = idx[:, :k]
    return np.stack([(lab[i] == c).mean(1) for c in range(k_cls)], 1)


def cv(p, s, y, k_cls, reps=20):
    rng, g = np.random.default_rng(0), []
    base = f1(y, p.argmax(1), k_cls)
    for _ in range(reps):
        perm, out = rng.permutation(len(y)), np.empty(len(y), int)
        for fold in np.array_split(perm, 5):
            rest = np.setdiff1d(perm, fold)
            out[fold] = mixed(p[fold], s[fold], pick(p[rest], s[rest], y[rest], k_cls))
        g.append(f1(y, out, k_cls) - base)
    return 100 * float(np.mean(g))


def stratified(y, frac, rng):
    keep = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        keep += list(rng.choice(rows, max(1, round(frac * len(rows))), replace=False))
    return np.sort(np.array(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', default='', help='default: results/sensitivity')
    args = ap.parse_args()
    root = Path(args.runs) if Path(args.runs).is_absolute() else ROOT / args.runs
    lines, report = [], {'about': __doc__, 'pairs': {}}
    say = lambda s='': (print(s, flush=True), lines.append(s))  # noqa: E731
    for src, tgt in PAIRS:
        k_cls = ALL[tgt]
        sp = load_splits(tgt)
        y_kb, y_val = sp['train'][1], sp['val'][1]
        acc = {'k': {k: [] for k in KS}, 'lam': {float(l): [] for l in LAMS}, 'size': {f: [] for f in SIZES},
               'noise': {r: [] for r in NOISE}, 'base': []}
        for seed in SEEDS:
            z = np.load(root / NET / f'seed{seed}' / src / f'cross_{tgt}.npz')
            p = z['prob_val'].astype(np.float64)
            acc['base'].append(f1(y_val, p.argmax(1), k_cls))
            idx = order(z['vec_val'], z['vec_train'], max(KS))
            for k in KS:
                acc['k'][k].append(cv(p, share(idx, y_kb, k, k_cls), y_val, k_cls))
            s10 = share(idx, y_kb, 10, k_cls)
            for l in LAMS:
                acc['lam'][float(l)].append(100 * f1(y_val, mixed(p, s10, l), k_cls))
            rng = np.random.default_rng(seed)
            for frac in SIZES:
                vals = []
                for _ in range(DRAWS if frac < 1 else 1):
                    keep = stratified(y_kb, frac, rng)
                    sub = order(z['vec_val'], z['vec_train'][keep], 10)
                    vals.append(cv(p, share(sub, y_kb[keep], 10, k_cls), y_val, k_cls, reps=4))
                acc['size'][frac].append(float(np.mean(vals)))
            for rate in NOISE:
                vals = []
                for _ in range(DRAWS if rate > 0 else 1):
                    lab = y_kb.copy()
                    flip = rng.random(len(lab)) < rate
                    lab[flip] = (lab[flip] + rng.integers(1, k_cls, flip.sum())) % k_cls
                    vals.append(cv(p, share(idx, lab, 10, k_cls), y_val, k_cls, reps=4))
                acc['noise'][rate].append(float(np.mean(vals)))
        m = {key: ({str(kk): float(np.mean(vv)) for kk, vv in val.items()} if isinstance(val, dict) else float(np.mean(val)))
             for key, val in acc.items()}
        report['pairs'][f'{src}->{tgt}'] = m
        say(f'\n== {src} -> {tgt}: network alone (validation) {m["base"]:.4f}; gain in Macro-F1 points')
        say('  k:              ' + '  '.join(f'k={k} {m["k"][str(k)]:+.2f}' for k in KS))
        say('  lam fixed, k=10:' + '  '.join(f'{float(l):.1f}:{m["lam"][str(float(l))] - 100 * m["base"]:+.1f}' for l in LAMS))
        say('  KB size:        ' + '  '.join(f'{int(f * 100)}% {m["size"][str(f)]:+.2f}' for f in SIZES))
        say('  wrong labels:   ' + '  '.join(f'{int(r * 100)}% {m["noise"][str(r)]:+.2f}' for r in NOISE))
    out = Path(args.out) if args.out else ROOT / 'results' / 'sensitivity'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sensitivity.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'sensitivity.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'saved {out / "sensitivity.txt"}')


if __name__ == '__main__':
    sys.exit(main())
