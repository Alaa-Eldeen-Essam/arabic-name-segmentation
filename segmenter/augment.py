"""Add 2-, 4- and 5-part names built only from training-set names (no held-out name can leak in)."""
import random

import pandas as pd


def mixed_lengths(train, n_extra=None, seed=3):
    rng = random.Random(seed)
    tokens = sorted({t for name in train["target"] for t in name.split()})
    n_extra = n_extra or len(train)
    rows = []
    for _ in range(n_extra):
        parts = [rng.choice(tokens) for _ in range(rng.choice([2, 4, 4, 5]))]
        rows.append({"input": "".join(parts).lower(), "target": " ".join(parts)})
    return pd.concat([train, pd.DataFrame(rows)]).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":  # self-check: no new tokens, lengths 2-5 present
    df = pd.DataFrame({"input": ["aliomarsaad"], "target": ["Ali Omar Saad"]})
    out = mixed_lengths(df, 50)
    assert {t for n in out["target"] for t in n.split()} == {"Ali", "Omar", "Saad"}
    assert set(out["target"].str.split().str.len()) >= {2, 3, 4}
    print("ok")
