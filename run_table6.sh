#!/usr/bin/env bash
# Table 6 and Table 7: MLF on the six datasets, seeds 42, 43, 44 (18 runs).
# About 5.5 GPU hours on one NVIDIA A800 80GB; peak memory about 14 GB.
# Safe to stop and restart: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
python download_models.py qwen3-4b
python -m mlf.train --datasets all --seeds 42,43,44 --runs runs
python - <<'PY'
import json
from pathlib import Path
import numpy as np
rows = {}
for d in ('Chn', 'Chn_all', 'Weibo', 'Waimai', 'Bili', 'Douyin'):
    f1, acc = [], []
    for s in (42, 43, 44):
        m = json.loads(Path(f'runs/qwen3-4b/fusion/seed{s}/{d}/metrics.json').read_text(encoding='utf-8'))['metrics_no_kb']['test']
        f1.append(m['macro_f1']); acc.append(m['acc'])
    rows[d] = f1
    print(f'{d:8s} Macro-F1 {np.mean(f1):.4f} +- {np.std(f1, ddof=1):.4f} | accuracy {np.mean(acc):.4f}')
print(f'mean Macro-F1 over six datasets {np.mean([np.mean(v) for v in rows.values()]):.4f}')
PY
