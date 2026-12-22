"""Analytic finite sampling, checked against masked re-normalization."""

import numpy as np
from scipy.special import softmax, expit
from sklearn.metrics import roc_auc_score


def patterns():
    rng = np.random.default_rng(216)
    out = {}
    for k in [1, 2, 3]:
        win = []
        other = []
        for i in range(12):
            for j in range(11 - k):
                a = np.zeros(120)
                a[i * 10 + j : i * 10 + j + k] = 1
                win.append(a)
                a = np.zeros(120)
                a[i * 10 + rng.choice(10, k, replace=False)] = 1
                other.append(a)
        out["drop" + str(k)] = np.stack(win)
        if k > 1:
            out["random" + str(k)] = np.stack(other)
    for stride in [2, 3]:
        out["stride" + str(stride)] = np.stack(
            [np.tile(np.arange(10) % stride != j, 12) for j in range(stride)]
        ).astype(float)
    return out


MASK = patterns()


def intervention(a, v, b, Y):
    w = softmax(a, axis=1)
    z = (w * v).sum(1)
    s = z + b

    def margins(score):
        return score[Y == 1, None] - score[None, Y == 0]

    ref = margins(s)
    auc = ((ref > 0) + 0.5 * (ref == 0)).mean()
    for test, m in MASK.items():
        den = 1 - w @ m.T
        assert den.min() > 0
        val = (z[:, None] - (w * v) @ m.T) / den
        # The network has independent per-frame features; masking after scoring is exact.
        direct = np.empty_like(val)
        for j, h in enumerate(m):
            keep = h == 0
            direct[:, j] = (softmax(a[:, keep], axis=1) * v[:, keep]).sum(1)
        err = abs(val - direct).max()
        np.testing.assert_allclose(val, direct, atol=1e-6, rtol=1e-6)
        scores = val + b[:, None]
        gap = margins(scores)
        worst = scores[Y == 1].min(1)[:, None] - scores[Y == 0].max(1)[None]
        yield dict(
            test=test,
            recompute_error=err,
            logit_mae=abs(z[:, None] - val).mean(),
            prob_mae=abs(expit(scores) - expit(s[:, None])).mean(),
            flip=((scores >= 0) != (s[:, None] >= 0)).mean(),
            rank_flip=((gap >= 0) != (ref[:, :, None] >= 0)).mean(),
            mean_worst_margin=worst.mean(),
            worst_margin=worst.min(),
            worst_pair_accuracy=(worst > 0).mean(),
            auc_delta=((gap > 0) + 0.5 * (gap == 0)).mean() - auc,
        )


def permutations(b, r, Y):
    rng = np.random.default_rng(329)
    auc = roc_auc_score(Y, b + r)
    for kind in ["matched", "random"]:
        values = []
        for j in range(20):
            ix = np.argsort(b) if kind == "matched" else rng.permutation(len(b))
            mapping = np.empty(len(b), dtype=int)
            for block in np.array_split(ix, len(b) // 4):
                mapping[block] = np.roll(block, rng.integers(1, len(block)))
            assert not (mapping == np.arange(len(b))).any()
            values.append(
                [roc_auc_score(Y, b + r[mapping]), abs(b - b[mapping]).mean()]
            )
        score, gap = np.mean(values, axis=0)
        yield dict(
            test=kind, auc=score, correct_minus_permuted=auc - score, base_gap=gap
        )
