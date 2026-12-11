# Multi-Platform Chinese Comments: Text Complexity and Multi-Layer Fusion Sentiment Classification

Code and data for the paper *Text Complexity Quantification and Multi-Layer Fusion
Sentiment Classification for Multi-Platform Chinese Comments*.

The repository holds three things:

1. **Text complexity** (`complexity/`, Section 3): how far a comment departs from
   standard written Chinese, from the text alone (no labels, no trained model).
2. **MLF** (`mlf/`, Section 4): the multi-layer fusion sentiment classifier
   (Qwen3-4B-Base with LoRA, three fused layers, attention pooling).
3. **Verified comments in a knowledge base vs retraining** (`tools/`, Section 5.4).

## Contents

```
complexity/
  complexity.py         Eqs. (1)-(5): word level, sentence level, corpus level
  run_table4.py         Table 4 for the six datasets
  lexicon/              Emoticons.txt (470), Slangs.txt (52), Stop.txt (47)
mlf/
  model.py              MLF, Eqs. (6)-(8)
  train.py              training and prediction (Table 3 settings)
  common.py             data loading, cleaning, metrics
tools/
  judge_same.py         knowledge base on the dataset MLF was trained on
  judge_cross.py        knowledge base on a new dataset (Table 9)
  judge_few.py          100 / 1000 verified comments: knowledge base vs retraining (Fig. 7)
  kb_sensitivity.py     neighbours, weight mu, size, wrong labels (Fig. 8)
  make_few.py           which 100 / 1000 comments (already in data/few/)
  add_amazon.py         downloads and splits the Amazon dataset
data/
  Chn, Chn_all, Weibo, Waimai, Bili, Douyin / train.tsv, val.tsv, test.tsv
  few/                  the 100 / 1000 comments of Fig. 7, per seed
  split_report.json     sizes, label counts and SHA-256 of every file
expected_results/expected_results.json   the paper's numbers, for comparison
download_models.py      Qwen3-4B-Base and LTP/small, SHA-256 checked
run_table6.sh           Table 6 and Table 7
run_kb.sh               Section 5.4
requirements.txt
```

## Data

Every file is UTF-8, tab-separated, with the header `label  text_a` (Bili and
Douyin also have an `id` column). Read it line by line and split on tabs, with no
quote handling (`csv.QUOTE_NONE`); some comments contain `"`.

| Dataset | Source                                             | Classes         | Train | Val  | Test |
| ------- | -------------------------------------------------- | --------------- | ----- | ---- | ---- |
| Chn     | ChnSentiCorp, PaddleHub release (official split)   | neg / pos       | 8909  | 1161 | 1200 |
| Chn_all | ChnSentiCorp_htl_all, ChineseNlpCorpus             | neg / pos       | 5590  | 621  | 1554 |
| Weibo   | 15,000 comments drawn from weibo_senti_100k        | neg / pos       | 10798 | 1199 | 3000 |
| Waimai  | waimai_10k, ChineseNlpCorpus                       | neg / pos       | 8625  | 959  | 2398 |
| Bili    | collected by the authors from Bilibili             | neg / neu / pos | 4117  | 458  | 1144 |
| Douyin  | collected by the authors from Douyin               | neg / neu / pos | 8100  | 900  | 2500 |
| Amazon  | Multilingual Amazon Reviews Corpus, C-MTEB 3-class | neg / neu / pos | 9000  | 900  | 3000 |

Labels: 0 negative, 1 positive (two classes); 0 negative, 1 neutral, 2 positive (three classes).

- **Bili and Douyin** were collected with the keywords "AI" and "人工智能与就业" and contain
  the comment text only. Three annotators labelled every comment independently from
  the text alone; the majority label is used, and the 153 comments (0.9%) on which all
  three differed were decided by a fourth person. Fleiss' kappa: 0.713 (Bili),
  0.729 (Douyin). Some comments begin with the reply form `name :` or contain `@name`,
  as written on the platform.
- **Chn, Chn_all, Weibo, Waimai** are public datasets, redistributed here for academic
  research only; copyright stays with their providers (see the paper, refs. [49-51]).
  Overlapping texts were removed from training and validation so that the three
  splits share no comment.
- **Amazon** is not redistributed (academic licence). `python -m tools.add_amazon`
  downloads the three source files, checks their SHA-256 and rebuilds the same split
  (seed 20261107; byte-identical to the files used in the paper).

## Setup

One GPU with at least 24 GB of memory for MLF (the paper used one NVIDIA A800
80GB, peak use about 14 GB). The complexity code and all scoring scripts run on a CPU.

```bash
pip install -r requirements.txt      # install torch for your CUDA first
python download_models.py            # Qwen3-4B-Base (about 8 GB) and LTP/small, into models/
```

## How to reproduce

### 1. Text complexity (Section 3, Table 4), CPU or GPU

```bash
python complexity/run_table4.py
```

Output: `results/complexity/table4.json` and one row per comment in
`results/complexity/features.csv.gz`. Single comments:

```python
import sys; sys.path.insert(0, 'complexity')
from complexity import Complexity
print(Complexity().score(['这家店yyds[赞]', '这家店很好。']))
```

### 2. MLF (Section 4, Tables 6 and 7), GPU

```bash
bash run_table6.sh
```

18 runs (6 datasets x seeds 42, 43, 44), about 5.5 GPU hours. Each run writes
`runs/qwen3-4b/fusion/seed<s>/<dataset>/metrics.json` (test accuracy and Macro-F1) and
`outputs.npz` (class probabilities and the 512-dimensional vectors z for
train/val/test). The epoch is chosen on validation Macro-F1; the test set is
predicted once at the end and never used for any choice.

### 3. Knowledge base vs retraining (Section 5.4, Table 9, Figs. 7 and 8)

```bash
bash run_kb.sh        # after run_table6.sh
```

About 6 GPU hours, then scoring on the CPU. The knowledge base never
changes MLF's parameters: for a comment, the 10 most similar knowledge-base comments
(cosine similarity of z) give a label share s, and the answer is
argmax((1 - mu) p + mu s), Eq. (9). mu is chosen on the new dataset's validation
set; the knowledge base holds training comments only and the test set never enters it.
Amazon is trained once here, and Table 9, the continued training of Fig. 7 and Fig. 8
all read that run. The script covers Table 9, Fig. 8 and the Chn, Bili and Douyin
panels of Fig. 7; the two Amazon panels of Fig. 7 (Bili to Amazon and Douyin to
Amazon) use Amazon as the target and the same procedure, and their numbers are in
`expected_results/`. The Amazon numbers in `expected_results/` come from two trainings
of the same recipe, so a fresh run reproduces them within the spread described at the
end of this section.

## Expected results

All numbers are on the test set and are means over seeds 42, 43 and 44 unless
marked otherwise. `expected_results/expected_results.json` has every number
below plus the per-seed values where available.

**Table 4, corpus complexity lambda(c)** (exact; no randomness)

| Weibo | Douyin | Bili  | Chn   | Waimai | Chn_all |
| ----- | ------ | ----- | ----- | ------ | ------- |
| 0.230 | 0.204  | 0.193 | 0.126 | 0.124  | 0.111   |

**Table 6 and 7, MLF**

|                | Chn    | Chn_all | Weibo  | Waimai | Bili   | Douyin | Mean   |
| -------------- | ------ | ------- | ------ | ------ | ------ | ------ | ------ |
| Macro-F1       | 0.9380 | 0.9226  | 0.9675 | 0.9107 | 0.8076 | 0.8208 | 0.8945 |
| Std over seeds | 0.0034 | 0.0051  | 0.0015 | 0.0016 | 0.0147 | 0.0047 |        |
| Accuracy       | 0.9381 | 0.9329  | 0.9676 | 0.9213 | 0.8126 | 0.8269 |        |

**Table 8, encoder and head** (test Macro-F1, mean +- standard deviation over seeds 42-44)

| Head   | Encoder                   | Bili            | Douyin          | Chn_all         | Mean   |
| ------ | ------------------------- | --------------- | --------------- | --------------- | ------ |
| fusion | RoBERTa-wwm-ext-base      | 0.7214 +- 0.0066 | 0.7808 +- 0.0061 | 0.9044 +- 0.0004 | 0.8022 |
| fusion | RoBERTa-wwm-ext-large     | 0.7407 +- 0.0048 | 0.7844 +- 0.0069 | 0.9040 +- 0.0113 | 0.8097 |
| fusion | Erlangshen-DeBERTa-v2-710M | 0.7357 +- 0.0092 | 0.7895 +- 0.0055 | 0.9108 +- 0.0028 | 0.8120 |
| fusion | Qwen3-0.6B-Base           | 0.7357 +- 0.0121 | 0.7829 +- 0.0082 | 0.9099 +- 0.0036 | 0.8095 |
| fusion | Qwen3-1.7B-Base           | 0.7779 +- 0.0090 | 0.8090 +- 0.0102 | 0.9180 +- 0.0044 | 0.8350 |
| fusion | Qwen3-4B-Base             | 0.8068 +- 0.0080 | 0.8208 +- 0.0047 | 0.9185 +- 0.0012 | 0.8487 |
| fusion | Qwen3-8B-Base             | 0.8278 +- 0.0143 | 0.8370 +- 0.0026 | 0.9222 +- 0.0056 | 0.8623 |
| plain  | Qwen3-0.6B-Base           | 0.7398 +- 0.0149 | 0.7871 +- 0.0081 | 0.9052 +- 0.0045 | 0.8107 |
| plain  | Qwen3-1.7B-Base           | 0.7817 +- 0.0055 | 0.8105 +- 0.0067 | 0.9119 +- 0.0051 | 0.8347 |
| plain  | Qwen3-4B-Base             | 0.8083 +- 0.0034 | 0.8246 +- 0.0072 | 0.9197 +- 0.0044 | 0.8509 |
| plain  | Qwen3-8B-Base             | 0.8340 +- 0.0102 | 0.8378 +- 0.0107 | 0.9239 +- 0.0095 | 0.8652 |

`fusion` is the paper's three-layer fusion with attention pooling and the
classifier; `plain` is the last token of the last layer with a linear layer. The
RoBERTa and DeBERTa rows fine-tune all parameters (learning rate 1e-5 to 3e-5);
the Qwen3 rows use the Table 3 recipe. The eleven rows vary the encoder and the
head; the numbers are in `expected_results/expected_results.json`.

**Section 5.4, knowledge base on the dataset MLF was trained on**: validation
Macro-F1 changes by +0.02% on average over the six datasets and by at most 0.6% on
any one; the 10 neighbours' majority label equals MLF's prediction for 94.7%-99.8%
of validation comments.

**Table 9, knowledge base on a new dataset** (test Macro-F1)

| Training dataset | New dataset | Without | With knowledge base |
| ---------------- | ----------- | ------- | ------------------- |
| Waimai           | Chn         | 0.8575  | 0.9075              |
| Amazon           | Bili        | 0.4939  | 0.6773              |
| Douyin           | Bili        | 0.7901  | 0.7955              |
| Amazon           | Douyin      | 0.5234  | 0.7054              |
| Bili             | Douyin      | 0.8054  | 0.7998              |
| Bili             | Amazon      | 0.6445  | 0.7640              |
| Douyin           | Amazon      | 0.6181  | 0.7703              |

Five directions pass the knowledge-base rules; on Bili-Douyin the change stays
within 0.6% either way.

**Fig. 7, 1000 verified comments** (test Macro-F1; knowledge base / from scratch / continued)

| Waimai to Chn            | Amazon to Bili           | Amazon to Douyin         | Bili to Amazon           | Douyin to Amazon         |
| ------------------------ | ------------------------ | ------------------------ | ------------------------ | ------------------------ |
| 0.8892 / 0.9247 / 0.9219 | 0.6354 / 0.7926 / 0.7736 | 0.6551 / 0.8014 / 0.7850 | 0.7540 / 0.7885 / 0.7892 | 0.7638 / 0.7885 / 0.7911 |

With 100 comments: 0.8623 / 0.9119 / 0.8958 (Waimai to Chn), 0.6182 / 0.7353 / 0.6646
(Amazon to Bili), 0.6256 / 0.7559 / 0.7184 (Amazon to Douyin), 0.7132 / 0.7740 / 0.7618
(Bili to Amazon), 0.7206 / 0.7740 / 0.7746 (Douyin to Amazon).

**Fig. 8** (validation, change in Macro-F1): at least +3.19% for any number of
neighbours from 1 to 50; with 10% of the comments in the knowledge base
+2.43%, +13.79%, +17.02%; with 30% wrong labels +1.98%, +11.79%, +14.02%
(Waimai to Chn, Amazon to Bili, Amazon to Douyin).

**How close a rerun should be.** The complexity numbers are exact. MLF runs on a GPU
are not bit-for-bit repeatable: with the same seed, data and GPU type, a rerun
matched the original in the first epoch and then drifted slightly, so the chosen
epoch can differ. Expect per-seed Macro-F1 within about one standard deviation of
the table (for example about +-0.015 on Bili) and three-seed means within about
0.01. The Amazon rows are the most exposed, since each rests on a single training of
a 3-class dataset whose training split has 9000 comments. Two trainings of the same
recipe, same seeds and same data gave three-seed test Macro-F1 of 0.4939 for Amazon
to Bili in one and 0.4665 in the other, with no knowledge base and nothing else
changed, so read the Amazon rows as reproducible in sign and rough size rather than
to the second decimal. The conclusions (MLF above the comparison models, the
knowledge base helping only on a new and different dataset, retraining ahead of the
knowledge base) hold across seeds.

## Contact

The manuscript is currently under review. This repository is published so that
reviewers and readers can inspect and rerun the code and data. For any question
about the code, the data or the paper, please contact the corresponding author:

- Zhiying Wei, Anhui University of Finance and Economics
  - weizhiying@aufe.edu.cn

## License

Code: MIT, see [LICENSE](LICENSE). The Bili and Douyin data are released for
academic research only. Chn, Chn_all, Weibo and Waimai keep the terms of their
original providers.
