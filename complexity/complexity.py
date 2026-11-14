# -*- coding: utf-8 -*-
"""Multi-dimensional text complexity (Section 3 of the paper).

Only the comment text is used: no sentiment label, no trained model, no
constant estimated from the datasets. The same code, lexicons and weights
are used for every dataset, so corpus complexities can be compared.

Cleaning (Section 3): whitespace runs are merged; platform text that the
writer did not type is removed (@name, reply @name, the repost mark //), as
are half-width question marks produced by broken encoding (between two
Chinese characters, or two or more in a row).

Word level, Eqs. (1)-(2): emoticons are replaced by one placeholder each, the
comment is segmented with jieba, function words (lexicon/Stop.txt) are
removed, and every remaining token w scores
    a(w) = 1 - exp(-4 (I_emo + I_abb + I_slg + I_aln)),
where I_emo = emoticon (lexicon/Emoticons.txt or a Unicode emoji),
I_abb = letters only, I_slg = internet slang (lexicon/Slangs.txt),
I_aln = Latin letters mixed with digits or Chinese characters.
alpha_i is the mean of a(w); 0 when no token is left.

Sentence level, Eqs. (3)-(4): emoticons are removed, the comment is split
into clauses, clauses without a Chinese character are dropped, and LTP
(LTP/small) gives words, part-of-speech tags and dependency heads.
    S_np  clauses whose head word is not a verb or adjective / clauses
    S_cd  1 - F/100, F = (n + a + p - r - v - d - e + 100) / 2 in percent of
          the words (punctuation not counted)
    S_im  (sentence-final modal particles + interjections + onomatopoeia +
          first/second-person pronouns) / clauses, capped at 1
    S_nw  mean of three 0/1 flags: stacked punctuation, a character repeated
          three or more times, no sentence-final mark (comments with Chinese
          characters only)
    S_i = mean of the four; S_np, S_cd, S_im are 0 when there is no clause.

Corpus level, Eq. (5): lambda_i = 0.5 alpha_i + 0.5 S_i; lambda(c) is the
mean over the comments of dataset c.

    from complexity import Complexity
    rows = Complexity().score(["这家店yyds[赞]", "这家店很好。"])

The numbers of Table 4 were computed with LTP 4.2.13 and jieba 0.42.1.
"""
import math
import re
from pathlib import Path

import jieba

HERE = Path(__file__).resolve().parent
LEXICON = HERE / 'lexicon'
K = 4.0
OMEGA = 0.5

# ---------------------------------------------------------------- characters
CJK = '一-鿿'
RE_WS = re.compile(r'\s+')
RE_MENTION = re.compile(r'(?:回复)?@[^\s:：,，。.!！?？;；@/\[\]【】#]{1,30}\s?[:：]?')
RE_SLASHES = re.compile(r'//+')
RE_GARBLED = re.compile(rf'(?<=[{CJK}])\?+(?=[{CJK}])|\?{{2,}}')
RE_BRACKET = re.compile(r'\[([^\[\]\s]{1,10})\]')
RE_EMOJI = re.compile('[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F'
                      '\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F'
                      '\U0001FA70-\U0001FAFF\U00002702-\U000027B0☀-➿]')
PLACEHOLDER = ''   # private-use character; jieba keeps it as one token
RE_LATIN_WORD = re.compile(r'[A-Za-z]+(?:\.[A-Za-z]+)*')
RE_LATIN = re.compile(r'[A-Za-z]')
RE_DIGIT_OR_CJK = re.compile(r'[0-9一-鿿]')
RE_HAN = re.compile(r'[一-鿿]')
RE_SPLIT = re.compile(r'[。！？!?；;，,、…~～：:\s]+')
RE_STACK = re.compile(r'[!！?？]{2,}|[.。]{3,}|[~～]{2,}')
RE_LENGTHEN = re.compile(r'([一-鿿A-Za-z])\1{2,}')
END = '。！？!?…~～.'
CLOSERS = '"\'”’）)」』】》'
MODAL = set('吧呢啊嘛哦啦呀哇呗咯哟吗噢喔咧嘞')
PERSON = {'我', '我们', '咱', '咱们', '俺', '你', '你们', '您'}
FORMAL = ('n', 'a', 'p')        # nouns (n*), adjectives, prepositions
CONTEXT = ('r', 'v', 'd', 'e')  # pronouns, verbs, adverbs, interjections


def read_lines(path):
    return [line.strip() for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]


def normalize_ws(text):
    return RE_WS.sub(' ', text).strip()


def clean(text):
    """Remove platform text and broken question marks; keep the original if nothing is left."""
    t = RE_MENTION.sub(' ', text)
    t = RE_SLASHES.sub(' ', t)
    t = RE_GARBLED.sub(' ', t)
    t = normalize_ws(t)
    return t if t else text


class Complexity:
    def __init__(self, lexicon_dir=LEXICON, device=None, ltp_model=''):
        self.emoticons = set(read_lines(Path(lexicon_dir) / 'Emoticons.txt'))
        self.slang = set(read_lines(Path(lexicon_dir) / 'Slangs.txt'))
        self.stop = set(read_lines(Path(lexicon_dir) / 'Stop.txt'))
        import os
        import torch
        from ltp import LTP
        # models/ltp-small (download_models.py) if present, else the hub name
        local = HERE.parent / 'models' / 'ltp-small'
        path = ltp_model or (str(local) if (local / 'config.json').exists() else 'LTP/small')
        try:
            self.ltp = LTP(path)
        except Exception:
            # the LTP/small weights predate torch's weights-only loading
            os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
            self.ltp = LTP(path)
        if device or torch.cuda.is_available():
            self.ltp.to(device or 'cuda')

    # ------------------------------------------------------------ word level
    def flags(self, w):
        """(I_abb, I_emo, I_slg, I_aln) of one token."""
        abb = int(RE_LATIN_WORD.fullmatch(w) is not None)
        emo = int(w == PLACEHOLDER)
        slg = int(w in self.slang)
        aln = int(RE_LATIN.search(w) is not None and RE_DIGIT_OR_CJK.search(w) is not None)
        return abb, emo, slg, aln

    def word_level(self, text):
        t = RE_BRACKET.sub(lambda m: PLACEHOLDER if m.group(1) in self.emoticons else m.group(0), text)
        t = RE_EMOJI.sub(PLACEHOLDER, t)
        words = [w for w in jieba.lcut(t) if w not in self.stop]
        counts = [0, 0, 0, 0]
        total = 0.0
        for w in words:
            f = self.flags(w)
            for i in range(4):
                counts[i] += f[i]
            total += 1 - math.exp(-K * sum(f))
        return {'alpha': total / len(words) if words else 0.0, 'n_words': len(words),
                'n_abb': counts[0], 'n_emo': counts[1], 'n_slg': counts[2], 'n_aln': counts[3]}

    # -------------------------------------------------------- sentence level
    def strip_emoticons(self, text):
        t = RE_BRACKET.sub(lambda m: ' ' if m.group(1) in self.emoticons else m.group(0), text)
        return RE_EMOJI.sub(' ', t)

    def parse(self, clauses, batch=256):
        out = []
        for i in range(0, len(clauses), batch):
            o = self.ltp.pipeline([c[:200] for c in clauses[i:i + batch]], tasks=['cws', 'pos', 'dep'])
            out += [(w, p, d['head']) for w, p, d in zip(o.cws, o.pos, o.dep)]
        return out

    @staticmethod
    def sentence_level(parsed, body):
        n_cl = no_pred = n_w = formal = context = inter = 0
        for words, pos, heads in parsed:
            idx = [i for i, p in enumerate(pos) if p != 'wp']
            if not idx:
                continue
            n_cl += 1
            no_pred += not any(pos[i] in ('v', 'a') for i in idx if heads[i] == 0)
            n_w += len(idx)
            formal += sum(pos[i].startswith(FORMAL) for i in idx)
            context += sum(pos[i].startswith(CONTEXT) for i in idx)
            inter += sum(pos[i] in ('e', 'o') or words[i] in PERSON for i in idx)
            if pos[idx[-1]] == 'u' and words[idx[-1]] in MODAL:
                inter += 1
        stack = float(bool(RE_STACK.search(body)))
        lengthen = float(bool(RE_LENGTHEN.search(body)))
        tail = re.sub(r'\s+$', '', body).rstrip(CLOSERS)
        no_end = float(bool(RE_HAN.search(body)) and (not tail or tail[-1] not in END))
        s = {'n_clauses': n_cl, 'stack': stack, 'lengthen': lengthen, 'no_end': no_end,
             'S_nw': (stack + lengthen + no_end) / 3}
        if n_cl:
            f, c = 100 * formal / n_w, 100 * context / n_w
            s.update(S_np=no_pred / n_cl, S_cd=1 - ((f - c + 100) / 2) / 100, S_im=min(1.0, inter / n_cl))
        else:
            s.update(S_np=0.0, S_cd=0.0, S_im=0.0)
        return s

    # ---------------------------------------------------------------- scores
    def score(self, texts):
        """One dict per comment (None for an empty comment): alpha, the four
        sentence items, S and lambda."""
        cleaned = [clean(normalize_ws(t)) if normalize_ws(t) else '' for t in texts]
        bodies = [self.strip_emoticons(t) for t in cleaned]
        clauses = [[c for c in RE_SPLIT.split(b) if RE_HAN.search(c)] for b in bodies]
        parsed = self.parse([c for cl in clauses for c in cl])
        out, k = [], 0
        for t, b, cl in zip(cleaned, bodies, clauses):
            p = parsed[k:k + len(cl)]
            k += len(cl)
            if not t:
                out.append(None)
                continue
            r = {'n_chars': len(t), **self.word_level(t), **self.sentence_level(p, b)}
            r['S'] = (r['S_np'] + r['S_cd'] + r['S_im'] + r['S_nw']) / 4
            r['lambda'] = OMEGA * r['alpha'] + (1 - OMEGA) * r['S']
            out.append(r)
        return out
