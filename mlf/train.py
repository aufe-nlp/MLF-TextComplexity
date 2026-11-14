"""Train MLF (Sections 4 and 5.1.2 of the paper).

Training data and settings are those of Table 3. The epoch is chosen on
validation Macro-F1 only (at most 8 epochs, stop after 2 without
improvement). The test split is predicted once, after training, and never
takes part in any choice. Class probabilities and the 512-dimensional
comment vectors z are saved for train/val/test, so that every knowledge-base
experiment of Section 5.4 runs afterwards on a CPU.

  python -m mlf.train --datasets all --seeds 42,43,44                 Table 6
  python -m mlf.train --datasets Waimai --cross Chn --save-weights    a trained MLF reads a new dataset
  python -m mlf.train --datasets Chn --few 100                        trained on 100 rows only (Fig. 7)
  python -m mlf.train --datasets Chn --few 100 --init PATH            continued training (Fig. 7)

Output: <runs>/qwen3-4b/fusion/seed<seed>/<dataset>/metrics.json, outputs.npz
(and cross_<target>.npz, weights.pt when asked). The folder layout is the one
the scripts in tools/ read.
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import ALL, DATASETS, ROOT, load_splits, metrics, save_json
from .model import LAYERS, LORA_R, build

SPEC = {'lr': 1e-4, 'head_lr': 5e-4, 'epochs': 8, 'patience': 2, 'batch': 16}
NAME = Path('qwen3-4b') / 'fusion'
# The comment is wrapped so that the last token is asked about its sentiment.
# Only the comment is truncated, never the template.
PREFIX = '评论：'
SUFFIX = '\n这条评论的情感倾向是'
LABEL_SMOOTHING = 0.1
MAX_LEN = 512
FEW_EPOCH_ROWS = 1000   # --few: rows per epoch (the N rows repeated round(1000 / N) times)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Rows:
    """Token rows and the span of the comment inside each row."""

    def __init__(self, tok):
        enc = lambda s: tok(s, add_special_tokens=False)['input_ids']  # noqa: E731
        self.pre, self.suf = enc(PREFIX), enc(SUFFIX)

    def plain(self, body):
        b = body[:MAX_LEN - len(self.pre) - len(self.suf)]
        return self.pre + b + self.suf, (len(self.pre), len(self.pre) + len(b))


def batches(lengths, size, rng=None):
    """Length-bucketed batches. With rng: shuffled for training."""
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(-lengths, kind='stable')
        return [order[i:i + size] for i in range(0, len(order), size)]
    order = rng.permutation(len(lengths))
    out = []
    for s in range(0, len(order), size * 50):
        chunk = order[s:s + size * 50]
        chunk = chunk[np.argsort(lengths[chunk], kind='stable')]
        out += [chunk[i:i + size] for i in range(0, len(chunk), size)]
    rng.shuffle(out)
    return out


def collate(rows, index, pad, device):
    ids, spans = rows
    width = max(len(ids[i]) for i in index)
    x = torch.full((len(index), width), pad, dtype=torch.long)
    m = torch.zeros((len(index), width), dtype=torch.long)
    p = torch.zeros((len(index), width), dtype=torch.long)
    for k, i in enumerate(index):
        x[k, :len(ids[i])] = torch.tensor(ids[i])
        m[k, :len(ids[i])] = 1
        a, b = spans[i]
        p[k, a:max(b, a + 1)] = 1
    return x.to(device), m.to(device), p.to(device)


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)


@torch.no_grad()
def encode(model, rows, pad, device, size):
    model.eval()
    probs = vecs = None
    for index in batches([len(r) for r in rows[0]], size):
        x, m, p = collate(rows, index, pad, device)
        with autocast(device):
            logits, z = model(x, m, p)
        pr = torch.softmax(logits.float(), -1).cpu().numpy()
        v = z.float().cpu().numpy()
        if probs is None:
            probs = np.zeros((len(rows[0]), pr.shape[1]), dtype=np.float32)
            vecs = np.zeros((len(rows[0]), v.shape[1]), dtype=np.float32)
        probs[index], vecs[index] = pr, v
    return probs, vecs


def few_rows(dataset, seed, n, train):
    """The n training rows fixed for this seed by tools/make_few.py."""
    doc = json.loads((ROOT / 'data' / 'few' / f'{dataset}.json').read_text(encoding='utf-8'))
    if hashlib.sha256((ROOT / 'data' / dataset / 'train.tsv').read_bytes()).hexdigest() != doc['train_sha256']:
        raise SystemExit(f'data/few/{dataset}.json was built for another {dataset} training set')
    idx = doc['rows'][str(seed)][str(n)]
    return [train[0][i] for i in idx], train[1][idx]


def load_init(model, path):
    """Copy the trainable weights of an MLF trained on another dataset."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if set(state) != set(named):
        raise SystemExit(f'{path} does not fit this network')
    with torch.no_grad():
        for k, v in state.items():
            named[k].copy_(v.to(named[k].device, named[k].dtype))


def cross_targets(args, dataset):
    return [t for t in args.cross.split(',') if t and t != dataset] if args.cross else []


def encode_cross(args, model, tok, builder, dataset, pad, device, size, out):
    """The MLF trained on this dataset reads another dataset without being
    trained on it. Only probabilities and vectors are saved, no labels."""
    for target in cross_targets(args, dataset):
        splits = load_splits(target, args.limit)
        arrays = {}
        for s in ('train', 'val', 'test'):
            toks = tok(splits[s][0], add_special_tokens=False)['input_ids']
            rows = tuple(map(list, zip(*[builder.plain(b) for b in toks])))
            arrays[f'prob_{s}'], v = encode(model, rows, pad, device, size * 2)
            arrays[f'vec_{s}'] = v.astype(np.float16)
        np.savez_compressed(out / f'cross_{target}.npz', **arrays)
        print(f'  [{dataset} -> {target}] saved probabilities and vectors', flush=True)


def train_one(args, dataset, seed, out, tok, device):
    classes = ALL[dataset]
    splits = load_splits(dataset, args.limit)
    if args.few:
        splits['train'] = few_rows(dataset, seed, args.few, splits['train'])
    builder = Rows(tok)
    toks = {s: tok(splits[s][0], add_special_tokens=False)['input_ids'] for s in splits}
    rows = {s: tuple(map(list, zip(*[builder.plain(b) for b in toks[s]]))) for s in toks}
    pad = tok.pad_token_id
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    set_seed(seed)
    model = build(args.model_path, classes, device, grad_ckpt=device.type == 'cuda')
    init = ''
    if args.init:
        init = args.init.format(seed=seed)
        load_init(model, init if Path(init).is_absolute() else ROOT / init)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{'params': backbone_params, 'lr': SPEC['lr']}, {'params': model.head_parameters(), 'lr': SPEC['head_lr']}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    epochs = args.epochs or SPEC['epochs']
    size = args.batch or SPEC['batch']
    reps = max(1, round(FEW_EPOCH_ROWS / len(splits['train'][1]))) if args.few else 1
    train_rows = tuple(r * reps for r in rows['train'])
    per_epoch = math.ceil(len(train_rows[0]) / size)
    steps = epochs * per_epoch
    warm = max(1, int(0.3 * per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    y_train = torch.as_tensor(np.tile(splits['train'][1], reps), device=device)
    # class weights N / (C * N_k), Section 4.3
    counts = np.bincount(splits['train'][1], minlength=classes)
    class_weights = len(splits['train'][1]) / (classes * np.maximum(counts, 1))
    weight = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)

    best, best_state, best_epoch, bad, log = -1.0, None, 0, 0, []
    started = time.time()
    for epoch in range(epochs):
        model.train()
        total, seen, t0 = 0.0, 0, time.time()
        plan = batches([len(r) for r in train_rows[0]], size, rng)
        for step, index in enumerate(plan):
            x, m, p = collate(train_rows, index, pad, device)
            yb = y_train[torch.as_tensor(index, device=device)]
            with autocast(device):
                logits, _ = model(x, m, p)
            loss = F.cross_entropy(logits.float(), yb, weight=weight, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + model.head_parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(index)
            seen += len(index)
            if (step + 1) % max(1, len(plan) // 4) == 0:
                print(f'    epoch {epoch + 1} step {step + 1}/{len(plan)} loss {total / seen:.4f} '
                      f'({(time.time() - started) / 60:.1f} min)', flush=True)
        p_val, _ = encode(model, rows['val'], pad, device, size * 2)
        val = metrics(splits['val'][1], p_val.argmax(1), classes)
        log.append({'epoch': epoch + 1, 'train_loss': total / seen, 'seconds': round(time.time() - t0, 1),
                    **{f'val_{k}': v for k, v in val.items()}})
        print(f'  [{dataset}] epoch {epoch + 1}: val acc {val["acc"]:.4f} macro-F1 {val["macro_f1"]:.4f} '
              f'({time.time() - t0:.0f} s)', flush=True)
        if val['macro_f1'] > best + 1e-6:
            best, best_epoch, bad = val['macro_f1'], epoch + 1, 0
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.named_parameters() if v.requires_grad}
        else:
            bad += 1
            if bad >= SPEC['patience']:
                break
    with torch.no_grad():
        named = dict(model.named_parameters())
        for k, v in best_state.items():
            named[k].copy_(v.to(named[k].device))
    train_seconds = time.time() - started
    if args.save_weights:
        torch.save(best_state, out / 'weights.pt')

    arrays = {}
    for s in ('train', 'val', 'test'):
        arrays[f'prob_{s}'], arrays[f'vec_{s}'] = encode(model, rows[s], pad, device, size * 2)
    if args.cross:
        encode_cross(args, model, tok, builder, dataset, pad, device, size, out)

    result = {s: metrics(splits[s][1], arrays[f'prob_{s}'].argmax(1), classes) for s in ('train', 'val', 'test')}
    for s in ('train', 'val', 'test'):
        arrays[f'vec_{s}'] = arrays[f'vec_{s}'].astype(np.float16)
        arrays[f'y_{s}'] = splits[s][1]
    np.savez_compressed(out / 'outputs.npz', **arrays)
    hyper = {**SPEC, 'layers': list(LAYERS), 'lora_r': LORA_R, 'batch': size, 'epochs': epochs, 'max_len': MAX_LEN,
             'label_smoothing': LABEL_SMOOTHING, 'class_weights': [round(float(w), 4) for w in class_weights],
             'warmup_steps': warm}
    if args.few or init:
        hyper.update(few=args.few, few_repeats=reps, init=init)
    save_json(out / 'metrics.json', {
        'dataset': dataset, 'model': 'MLF (Qwen3-4B-Base, LoRA)', 'seed': seed, 'classes': classes, 'limit': args.limit,
        'sizes': {s: len(splits[s][1]) for s in splits}, 'metrics_no_kb': result,
        'best_epoch': best_epoch, 'epochs_run': len(log), 'log': log, 'train_seconds': round(train_seconds, 1),
        'trainable_params': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == 'cuda' else 0,
        'hyper': hyper})
    print(f'  [{dataset}] TEST: acc {result["test"]["acc"]:.4f} macro-F1 {result["test"]["macro_f1"]:.4f}'
          f' | val macro-F1 {result["val"]["macro_f1"]:.4f} | best epoch {best_epoch}'
          f' | {train_seconds / 60:.1f} min', flush=True)
    del model, opt, best_state
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', default='all', help='all = the six datasets of Table 6; Amazon on request')
    parser.add_argument('--seeds', default='42')
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--batch', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0, help='rows per split, for smoke tests only')
    parser.add_argument('--model-path', default='', help='default: models/qwen3-4b')
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--cross', default='', help='after training, also encode these datasets')
    parser.add_argument('--few', type=int, default=0, help='train on the N rows of data/few/<dataset>.json')
    parser.add_argument('--init', default='', help='start from these weights, {seed} is filled in')
    parser.add_argument('--save-weights', action='store_true', help='keep weights.pt for --init')
    args = parser.parse_args()
    if args.few and args.limit:
        raise SystemExit('--few picks rows of the whole training set; do not combine it with --limit')

    from transformers import AutoTokenizer
    args.model_path = args.model_path or str(ROOT / 'models' / 'qwen3-4b')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    names = list(DATASETS) if args.datasets == 'all' else args.datasets.split(',')
    for dataset in names:
        for target in cross_targets(args, dataset):
            if ALL[target] != ALL[dataset]:
                raise SystemExit(f'--cross {target} ({ALL[target]} classes) does not fit {dataset} ({ALL[dataset]} classes)')
    for seed in [int(s) for s in args.seeds.split(',')]:
        for dataset in names:
            out = ROOT / args.runs / NAME / f'seed{seed}' / dataset
            done = [out / 'metrics.json', out / 'outputs.npz'] + [out / f'cross_{t}.npz' for t in cross_targets(args, dataset)]
            done += [out / 'weights.pt'] if args.save_weights else []
            if all(f.exists() for f in done):
                print(f'skip {out.relative_to(ROOT)} (already done)', flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f'=== MLF / seed {seed} / {dataset} ===', flush=True)
            train_one(args, dataset, seed, out, tok, device)


if __name__ == '__main__':
    sys.exit(main())
