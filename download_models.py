#!/usr/bin/env python3
"""Download and verify Qwen3-4B-Base (the MLF encoder) and LTP/small (the parser of
Section 3.2).

Large weight files are checked against the SHA-256 published on Hugging Face,
so a file from any source is accepted only if it is byte-identical to the
official release. Sources are tried in turn: hf-mirror.com, ModelScope,
huggingface.co. Interrupted downloads resume from the .part file.
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'

SPECS = {
    'qwen3-4b': {
        'repo': 'Qwen/Qwen3-4B-Base',
        'small': ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                  'vocab.json', 'merges.txt', 'model.safetensors.index.json'],
        'large': {
            'model-00001-of-00003.safetensors': (3957900840, '4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241'),
            'model-00002-of-00003.safetensors': (3987450520, 'f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826'),
            'model-00003-of-00003.safetensors': (99630640, 'c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965'),
        },
    },
    # LTP parser of the sentence-level complexity (Section 3.2)
    'ltp-small': {
        'repo': 'LTP/small',
        'small': ['config.json', 'vocab.txt', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                  'added_tokens.json'],
        'large': {'pytorch_model.bin': (179675533, 'a64f412c8fc2181d228d1bea7da15f391dfe395f9073f97da250054f847869dc')},
    },
}


MODELSCOPE_REPO = {}


def urls(repo, name):
    yield f'https://hf-mirror.com/{repo}/resolve/main/{name}'
    yield f'https://www.modelscope.cn/models/{MODELSCOPE_REPO.get(repo, repo)}/resolve/master/{name}'
    yield f'https://huggingface.co/{repo}/resolve/main/{name}'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest):
    tmp = dest.with_suffix(dest.suffix + '.part')
    done = tmp.stat().st_size if tmp.exists() else 0
    request = urllib.request.Request(url, headers={'User-Agent': 'mlf-downloader'})
    if done:
        request.add_header('Range', f'bytes={done}-')
    with urllib.request.urlopen(request, timeout=60) as response:
        if done and response.status != 206:
            done = 0
        mode = 'ab' if done else 'wb'
        total = done
        mark = done
        with open(tmp, mode) as f:
            while True:
                block = response.read(4 * 1024 * 1024)
                if not block:
                    break
                f.write(block)
                total += len(block)
                if total - mark >= 512 * 1024 * 1024:
                    print(f'    {total / 1024**3:.1f} GiB', flush=True)
                    mark = total
    tmp.replace(dest)


def get(repo, name, folder, expected=None):
    dest = folder / name
    if dest.exists():
        if expected is None or (dest.stat().st_size == expected[0] and sha256(dest) == expected[1]):
            return
        dest.unlink()
    for url in urls(repo, name):
        for attempt in range(3):
            try:
                print(f'  {name} <- {url.split("/")[2]}', flush=True)
                fetch(url, dest)
                if expected and (dest.stat().st_size != expected[0] or sha256(dest) != expected[1]):
                    dest.unlink()
                    part = dest.with_suffix(dest.suffix + '.part')
                    if part.exists():
                        part.unlink()
                    raise ValueError('size or SHA-256 mismatch')
                return
            except Exception as error:
                print(f'    failed ({error}); retrying', flush=True)
    raise SystemExit(f'Could not download {repo}/{name} from any source')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='*', default=list(SPECS), help=f'any of {list(SPECS)}')
    args = parser.parse_args()
    for key in args.models:
        spec = SPECS[key]
        folder = MODELS / key
        folder.mkdir(parents=True, exist_ok=True)
        print(f'[{key}] {spec["repo"]}', flush=True)
        free = shutil.disk_usage(folder).free
        need = sum(size for size, _ in spec['large'].values())
        if free < need * 1.05:
            raise SystemExit(f'Not enough disk space for {key}: need {need / 1e9:.1f} GB, free {free / 1e9:.1f} GB. '
                             'Free some disk space first.')
        for name in spec['small']:
            get(spec['repo'], name, folder)
        for name, expected in spec['large'].items():
            get(spec['repo'], name, folder, expected)
        print(f'[{key}] verified', flush=True)


if __name__ == '__main__':
    sys.exit(main())
