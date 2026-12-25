"""Fold-fitted normalisation of the query-invariant channels (QIS / MC-EASE).

Every channel is standardised with statistics estimated on the training pairs
only, so validation/test rows never influence the transform.  ``z`` is the
released recipe (mean/SD); ``robust`` uses median/IQR; ``rank`` maps each
feature through the empirical training CDF to a normal score, which removes
the heavy tails of the log-count QIS columns and makes the transform
monotone-invariant to fold-specific scale drift.
"""
import math

import torch


def _quantiles(x):
    return (x.quantile(0.25, dim=0, keepdim=True), x.quantile(0.75, dim=0, keepdim=True))


class Normalizer:
    def __init__(self, kind="z"):
        assert kind in ("z", "robust", "rank"), kind
        self.kind = kind

    def fit(self, x):
        if self.kind == "z":
            self.mu, self.sd = x.mean(0, keepdim=True), x.std(0, keepdim=True) + 1e-6
        elif self.kind == "robust":
            q1, q3 = _quantiles(x)
            self.mu, self.sd = x.median(0, keepdim=True).values, (q3 - q1) / 1.349 + 1e-6
        else:
            self.sorted = [x[:, j].sort().values for j in range(x.shape[1])]
            self.n = x.shape[0]
        return self

    def __call__(self, x):
        if self.kind == "z" or self.kind == "robust":
            return (x - self.mu) / self.sd
        cols = []
        for j, t in enumerate(self.sorted):
            idx = torch.searchsorted(t, x[:, j].contiguous())
            u = (idx.to(x.dtype) + 0.5) / (self.n + 1.0)
            cols.append(math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0))
        return torch.stack(cols, 1)
