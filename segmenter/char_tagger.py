"""Character-level boundary tagger: for each letter, predict "a new name starts here".
It can only insert spaces and capitals, never change a letter.
Usage: python char_tagger.py train <dataset.csv> <out.pt> | eval <dataset.csv> <model.pt>"""
import json, sys, time

import torch
import torch.nn as nn

from augment import mixed_lengths
from data import four_part, load, split

ALPHA = "abcdefghijklmnopqrstuvwxyz"
IDX = {c: i + 1 for i, c in enumerate(ALPHA)}  # 0 = padding / unknown


class Tagger(nn.Module):
    def __init__(self, emb=32, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(len(ALPHA) + 1, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(self.emb(x))[0]).squeeze(-1)


def encode(names):
    m = max(map(len, names))
    return torch.tensor([[IDX.get(c, 0) for c in n] + [0] * (m - len(n)) for n in names])


def labels(targets):
    rows = []
    for t in targets:
        lab = []
        for w in t.split():
            lab += [1] + [0] * (len(w) - 1)
        rows.append(lab)
    m = max(map(len, rows))
    return torch.tensor([r + [-1] * (m - len(r)) for r in rows], dtype=torch.float)


def segment(model, names):
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(encode(names)))
    out = []
    for n, row in zip(names, p):
        words, cur = [], ""
        for i, c in enumerate(n):
            if i and row[i] > 0.5:
                words.append(cur); cur = ""
            cur += c
        words.append(cur)
        out.append(" ".join(w.capitalize() for w in words))
    return out


def train(csv, out, epochs=12, lexicon_csv=None, extra=60000, release=False):
    """lexicon_csv: add synthetic names from the bigger name list (held-out names removed unless release=True)."""
    torch.manual_seed(0)
    s, held = split(load(csv))
    base = load(csv) if release else s["train"]
    tr = mixed_lengths(base)
    if lexicon_csv:
        import pandas as pd
        from lexicon import build, synth
        words = build(base["target"], lexicon_csv, exclude=() if release else held)
        tr = pd.concat([tr, synth(words, extra)]).sample(frac=1, random_state=0).reset_index(drop=True)
    model, t0 = Tagger(), time.time()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        model.train()
        tr = tr.sample(frac=1, random_state=ep)
        for i in range(0, len(tr), 128):
            b = tr[i:i + 128]
            y = labels(list(b["target"])); mask = y >= 0
            loss = (lossf(model(encode(list(b["input"]))), y.clamp(min=0)) * mask).sum() / mask.sum()
            loss.backward(); opt.step(); opt.zero_grad()
        val = segment(model, list(s["val"]["input"]))
        acc = sum(a == b for a, b in zip(val, s["val"]["target"])) / len(val)
        print({"epoch": ep + 1, "val_exact": round(acc, 4), "sec": round(time.time() - t0)}, flush=True)
    torch.save(model.state_dict(), out)
    print("train rows", len(tr), "seconds", round(time.time() - t0))


def evaluate(csv, path, n=600):
    s, held = split(load(csv))
    model = Tagger(); model.load_state_dict(torch.load(path)); model.eval()
    sets = {"seen names": s["test_seen"][:n], "unseen names": s["test_unseen"].sample(n, random_state=1),
            "unseen, 4-part": four_part(s["train"], held, n=n // 2)}
    rep = {}
    for k, df in sets.items():
        t0 = time.time(); pred = segment(model, list(df["input"]))
        rep[k] = {"n": len(df), "char_tagger": round(sum(a == b for a, b in zip(pred, df["target"])) / len(df), 4),
                  "ms_per_name": round((time.time() - t0) / len(df) * 1000, 2)}
        print(k, rep[k])
    json.dump(rep, open(path + ".eval.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], lexicon_csv=sys.argv[4] if len(sys.argv) > 4 else None,
              release=len(sys.argv) > 5 and sys.argv[5] == "release")
    else:
        evaluate(sys.argv[2], sys.argv[3])
