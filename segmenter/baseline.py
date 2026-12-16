"""Dictionary word-break baseline: split with the longest known names (what a simple rule-based tool would do)."""
from functools import lru_cache


def dictionary_baseline(train_targets):
    """Split with the longest known names from training (what a simple rule-based tool would do)."""
    vocab = {t.lower(): t for n in train_targets for t in n.split()}
    longest = max(map(len, vocab))

    def seg(s):
        @lru_cache(None)
        def best(i):
            if i == len(s):
                return []
            for j in range(min(len(s), i + longest), i, -1):
                if s[i:j] in vocab and (rest := best(j)) is not None:
                    return [vocab[s[i:j]]] + rest
            return None
        out = best(0)
        return " ".join(out) if out else s
    return seg
