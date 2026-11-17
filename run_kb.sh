#!/usr/bin/env bash
# Section 5.4 (Table 9, Fig. 7, Fig. 8). Needs runs/ from run_table6.sh for the
# first result (knowledge base on the dataset MLF was trained on).
# GPU part: about 6 hours on one A800 (24 trainings + 18 short ones). Scoring
# (tools/*): CPU only, a few minutes per script.
# Safe to stop and restart: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
python download_models.py qwen3-4b
# Amazon is not redistributed (academic licence); this downloads and splits it
[ -f data/Amazon/test.tsv ] || python -m tools.add_amazon
train() { python -m mlf.train --seeds 42,43,44 "$@"; }

echo "== MLF trained on one dataset reads a new one (Table 9, Fig. 8)"
train --datasets Waimai --cross Chn --save-weights --runs runs_few/source
train --datasets Amazon --cross Bili,Douyin --save-weights --runs runs_few/source
# Amazon is trained once. judge_cross (Table 9), the continued training of Fig. 7
# (--init .../Amazon/weights.pt) and kb_sensitivity (Fig. 8) all read this same run,
# so the two sections report numbers obtained from the same weights.
train --datasets Bili --cross Douyin,Amazon --runs runs_cross
train --datasets Douyin --cross Bili,Amazon --runs runs_cross

echo "== 100 and 1000 verified comments: from scratch (B) and continued (C) (Fig. 7)"
W=runs_few/source/qwen3-4b/fusion/seed{seed}
for n in 100 1000; do
  train --datasets Chn,Bili,Douyin --few $n --runs runs_few/B$n
  train --datasets Chn --few $n --init $W/Waimai/weights.pt --runs runs_few/C$n
  train --datasets Bili,Douyin --few $n --init $W/Amazon/weights.pt --runs runs_few/C$n
done

echo "== scoring (CPU)"
python -m tools.judge_same --fusion runs --chn runs --out results/same_dataset
python -m tools.judge_cross --runs runs_few/source --target Chn --out results/cross_Chn
python -m tools.judge_cross --runs runs_few/source --target Bili --out results/cross_Bili_from_Amazon
python -m tools.judge_cross --runs runs_few/source --target Douyin --out results/cross_Douyin_from_Amazon
python -m tools.judge_cross --runs runs_cross --target Amazon --out results/cross_Amazon
python -m tools.judge_cross --runs runs_cross --target Douyin --out results/cross_Douyin_from_Bili
python -m tools.judge_cross --runs runs_cross --target Bili --out results/cross_Bili_from_Douyin
python -m tools.judge_few --runs runs_few --direct runs --out results/few
python -m tools.kb_sensitivity --runs runs_few/source --out results/sensitivity
echo "== done: see results/*/judge.txt and results/sensitivity/sensitivity.txt"
