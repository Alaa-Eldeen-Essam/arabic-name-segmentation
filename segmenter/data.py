"""Leak-free splits for the name-segmentation data.

Rows are split by *name token*: a share of the distinct names is held out, and every row that uses a held-out
name goes to the "unseen" test set. The rest is split randomly into train / validation / seen-test.
"""
import random

import pandas as pd


def load(csv_path):
    df = pd.read_csv(csv_path).dropna().drop_duplicates()
    df = df[df["input"].str.replace(" ", "").str.lower() == df["target"].str.replace(" ", "").str.lower()]
    return df.reset_index(drop=True)


def split(df, holdout=0.15, seed=42):
    rng = random.Random(seed)
    tokens = sorted({t for name in df["target"] for t in name.split()})
    rng.shuffle(tokens)
    held = set(tokens[: int(len(tokens) * holdout)])
    uses_held = df["target"].map(lambda n: any(t in held for t in n.split()))
    unseen, rest = df[uses_held], df[~uses_held].sample(frac=1, random_state=seed)
    n = len(rest)
    train, val, seen = rest[: int(n * 0.9)], rest[int(n * 0.9): int(n * 0.95)], rest[int(n * 0.95):]
    return {"train": train, "val": val, "test_seen": seen, "test_unseen": unseen}, held


def four_part(df, held, n=300, seed=7):
    """4-part names built only from held-out tokens (training only ever has 3-part names)."""
    rng = random.Random(seed)
    pool = sorted(held)
    rows = []
    for _ in range(n):
        parts = [rng.choice(pool) for _ in range(4)]
        rows.append({"input": "".join(parts).lower(), "target": " ".join(parts)})
    return pd.DataFrame(rows)


if __name__ == "__main__":  # self-check: no held-out token appears in train
    import sys
    df = load(sys.argv[1])
    s, held = split(df)
    train_tokens = {t for name in s["train"]["target"] for t in name.split()}
    assert not (train_tokens & held), "leak: held-out token in train"
    assert all(any(t in held for t in n.split()) for n in s["test_unseen"]["target"])
    print({k: len(v) for k, v in s.items()}, "held-out names:", len(held))
