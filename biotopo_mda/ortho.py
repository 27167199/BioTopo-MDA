"""MOPDDI-inspired orthogonalization and cross-branch decorrelation utilities.

Strictly QMP-free and fit only on training splits:
1. ``orthogonalize_bio_against_ease``: projects the 12-D kernel-diffusion dims of
   BioBridge (dims 4..15) onto the orthogonal complement of M3 MC-EASE (plus intercept)
   fit via ridge regression strictly on training pairs, removing linear redundancy with
   MC-EASE while preserving the 4-D label-free mechanistic overlap channels (dims 0..3).
2. ``branch_decorr_loss``: training-time soft cross-branch correlation penalty
   mean(Corr(Z_a, Z_b)^2) over distinct branches (opposite direction to Sinkhorn OT).
"""
from __future__ import annotations

import torch


def orthogonalize_bio_against_ease(
    raw_bio: dict[str, torch.Tensor],
    raw_ease: dict[str, torch.Tensor],
    start_col: int = 4,
    ridge: float = 1e-2,
) -> dict[str, torch.Tensor]:
    """Remove the linear component of raw_bio[:, start_col:] predictable from raw_ease (fit on train)."""
    X_tr = raw_ease["train"].float()
    Y_tr = raw_bio["train"][:, start_col:].float()
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)

    def _design(X: torch.Tensor) -> torch.Tensor:
        Xn = (X.float() - mu) / sd
        ones = torch.ones((Xn.shape[0], 1), device=Xn.device, dtype=Xn.dtype)
        return torch.cat([ones, Xn], dim=1)

    D_tr = _design(X_tr)
    p = D_tr.shape[1]
    reg = ridge * torch.eye(p, device=D_tr.device, dtype=D_tr.dtype)
    reg[0, 0] = 0.0  # do not penalize intercept
    W = torch.linalg.solve(D_tr.t() @ D_tr + reg, D_tr.t() @ Y_tr)

    out: dict[str, torch.Tensor] = {}
    for split, bio in raw_bio.items():
        D = _design(raw_ease[split])
        resid = bio[:, start_col:].float() - D @ W
        out[split] = torch.cat([bio[:, :start_col].float(), resid], dim=1).to(dtype=bio.dtype)
    return out


def _standardize_cols(Z: torch.Tensor) -> torch.Tensor:
    Zc = Z - Z.mean(0, keepdim=True)
    sd = Zc.std(0, keepdim=True)
    # Zero out near-constant columns so they contribute 0 correlation rather than NaN/blowup
    active = (sd > 1e-5).to(Z.dtype)
    return (Zc / sd.clamp(min=1e-5)) * active


def branch_decorr_loss(branches: list[torch.Tensor]) -> torch.Tensor:
    """Mean squared Pearson cross-correlation across all distinct pairs of branches."""
    if len(branches) < 2:
        return branches[0].new_zeros(()) if branches else torch.tensor(0.0)
    normed = [_standardize_cols(b) for b in branches]
    n = float(normed[0].shape[0])
    total = normed[0].new_zeros(())
    count = 0
    for i in range(len(normed)):
        for j in range(i + 1, len(normed)):
            C = (normed[i].t() @ normed[j]) / max(n - 1.0, 1.0)
            total = total + (C * C).mean()
            count += 1
    return total / max(count, 1)
