"""Modular alternative mechanisms for QMP-free BioTopo-MDA experiments.

Strictly QMP-free, strictly train-only (zero val/test inspection), and identity-safe
when disabled. Implements:
  1. PopularityBias (DCSE-style explicit b_d + b_m + masked degree terms)
  2. GradReverse + DegreeDiscriminator (FairACE-style adversarial degree debiasing)
  3. NonGNNHetHead (Diversification Across Predictors: raw-feature bilinear + masked Katz/RA)
  4. UnobsDrugNegSampler (ICML'25 exact same-drug degree-corrected negative sampler on A==0)
  5. dc_reweight_bce (importance-reweighted BCE on frozen negatives)
  6. scboost_ortho_loss & logit_decorr_loss (SCBoost residual projection & HGEN logit decorr)
  7. WithinDrugListNet (NerLTR-DTA vectorized per-drug listwise ranking loss)
  8. bin_pu_bce_loss, nnpu_bce_loss, pu_auc_loss (BIN-PU / nnPU / TKDE'25 PU-AUC)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Explicit Popularity / Degree Bias Separation (DCSE-style)
# ---------------------------------------------------------------------------

class PopularityBias(nn.Module):
    """Learnable per-node popularity biases + query-masked log-degree linear terms.

    Zero-initialized so adding it is an exact identity at epoch 0.
    When ``deg_only=True``, uses only the 2 parametric query-masked log-degree weights
    (eliminating per-node memorization/overfitting while separating degree popularity).
    """

    def __init__(self, n_mir: int, n_drug: int, deg_only: bool = False):
        super().__init__()
        self.deg_only = bool(deg_only)
        if not self.deg_only:
            self.b_mir = nn.Parameter(torch.zeros(n_mir))
            self.b_drug = nn.Parameter(torch.zeros(n_drug))
        else:
            self.register_parameter("b_mir", None)
            self.register_parameter("b_drug", None)
        self.w_deg = nn.Parameter(torch.zeros(2))

    def forward(self, r: torch.Tensor, d: torch.Tensor, z_dm: torch.Tensor, z_dd: torch.Tensor) -> torch.Tensor:
        out = self.w_deg[0] * z_dm + self.w_deg[1] * z_dd
        if not self.deg_only:
            out = out + self.b_mir[r] + self.b_drug[d]
        return out

    def reg_loss(self) -> torch.Tensor:
        if self.deg_only:
            return self.w_deg.sum() * 0.0
        return self.b_mir.pow(2).mean() + self.b_drug.pow(2).mean()


# ---------------------------------------------------------------------------
# 2. Adversarial Degree Debiasing (FairACE-style GRL)
# ---------------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, alpha)


class DegreeDiscriminator(nn.Module):
    """Predicts standardized query-masked (log_deg_m, log_deg_d) from fusion embedding h."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden, 2),
        )

    def forward(self, h: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(h, alpha))


# ---------------------------------------------------------------------------
# 3. Non-GNN Heterogeneous Predictor Head (Feature Bilinear + Masked Katz/RA)
# ---------------------------------------------------------------------------

class NonGNNHetHead(nn.Module):
    """Pure non-GNN residual branch (ZERO message-passing GNN layers).

    Combines raw node features (low-rank bilinear + MLP) with query-edge-masked
    non-GNN topological heuristics (3-path, Resource-Allocation 3-path, 5-path Katz,
    partner-profile cosines, and zero-diagonal feature-graph bridges).
    Zero-initialized output so it is an exact identity at epoch 0.
    """

    def __init__(self, d_mir: int, d_drug: int, n_topo: int = 10, rank: int = 64, dropout: float = 0.2,
                 topo_only: bool = False):
        super().__init__()
        self.topo_only = bool(topo_only)
        self.topo_norm = nn.LayerNorm(n_topo)
        if not self.topo_only:
            self.proj_m = nn.Sequential(nn.LayerNorm(d_mir), nn.Linear(d_mir, rank), nn.LeakyReLU(0.1))
            self.proj_d = nn.Sequential(nn.LayerNorm(d_drug), nn.Linear(d_drug, rank), nn.LeakyReLU(0.1))
            in_dim = 2 * rank + n_topo  # [u*v, |u-v|, topo]
        else:
            self.proj_m = None
            self.proj_d = None
            in_dim = n_topo
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.topo_skip = nn.Linear(n_topo, 1)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.zeros_(self.topo_skip.weight)
        nn.init.zeros_(self.topo_skip.bias)

    def forward(self, xr_r: torch.Tensor, xd_d: torch.Tensor, topo: torch.Tensor) -> torch.Tensor:
        t = self.topo_norm(topo)
        if self.topo_only:
            return (self.mlp(t) + self.topo_skip(t)).view(-1)
        u = self.proj_m(xr_r)
        v = self.proj_d(xd_d)
        feat = torch.cat([u * v, (u - v).abs(), t], dim=-1)
        return (self.mlp(feat) + self.topo_skip(t)).view(-1)


class NonGNNTopoComputer:
    """Computes query-edge-masked non-GNN Katz / Resource-Allocation / cosine pair features."""

    def __init__(self, ps):
        A = (ps.A > 0.5).float()
        self.A = A
        self.deg_r = A.sum(1)
        self.deg_d = A.sum(0)
        # Resource-allocation weighted 3-paths:
        # RA_d(r, d) = sum_{d'!=d, m'!=r} A[r,d'] A[m',d'] A[m',d] / deg_d[d']
        inv_dd = 1.0 / self.deg_d.clamp(min=1.0)
        inv_dr = 1.0 / self.deg_r.clamp(min=1.0)
        self.inv_dd = inv_dd
        self.inv_dr = inv_dr
        self.RA_d = ((A * inv_dd.unsqueeze(0)) @ A.t()) @ A          # [nm, nd]
        self.RA_m = A @ ((A.t() * inv_dr.unsqueeze(0)) @ A)          # [nm, nd]
        # Masked-ready sums for removing query edge (r, d)
        self.sum_inv_dd_r = A @ inv_dd                               # sum_{d'} A[r,d']/deg_d[d']
        self.sum_inv_dr_d = A.t() @ inv_dr                           # sum_{m'} A[m',d]/deg_r[m']
        self.ps = ps

    def __call__(self, r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        ps = self.ps
        q = self.A[r, d]
        dr = (self.deg_r[r] - q).clamp(min=0.0)
        dd = (self.deg_d[d] - q).clamp(min=0.0)
        # Exact masked 3-paths
        p3 = (ps.P3[r, d] - q * (ps.deg_r[r] + ps.deg_d[d] - 1.0)).clamp(min=0.0)
        # Exact masked RA_d: removing A[r,d]=1 removes:
        #   - walks with d'=d (contributes deg_d[d]/deg_d[d] = 1, wait: sum_{m'} A[m',d]*A[m',d]/deg_d[d] = 1)
        #   - walks with m'=r (contributes sum_{d'} A[r,d']/deg_d[d'])
        #   - double-counted (m'=r, d'=d): 1/deg_d[d]
        ra_d = (self.RA_d[r, d] - q * (1.0 + self.sum_inv_dd_r[r] - self.inv_dd[d])).clamp(min=0.0)
        ra_m = (self.RA_m[r, d] - q * (1.0 + self.sum_inv_dr_d[d] - self.inv_dr[r])).clamp(min=0.0)
        # Exact masked 5-paths (from PairStruct.qis)
        u = ps.A[r]
        Gd_ = ps.Cd[d]
        Gu = ps.AG[r]
        ed = F.one_hot(d, ps.A.shape[1]).float()
        p5m = ((Gu - Gd_ - (ps.deg_r[r] - 1.0).unsqueeze(1) * ed) * (Gd_ - u)).sum(1)
        p5 = torch.where(q > 0.5, p5m, ps.P5[r, d]).clamp(min=0.0)
        # Katz-like normalized combination + cosine profiles + zero-diagonal similarity bridges
        katz = torch.log1p(0.1 * p3 + 0.005 * p5)
        pd_ = u @ ps.ud - q.unsqueeze(1) * ps.ud[d]
        pr_ = ps.A[:, d].t() @ ps.ur - q.unsqueeze(1) * ps.ur[r]
        cos_d = (F.normalize(pd_, dim=1) * ps.ud[d]).sum(1)
        cos_r = (F.normalize(pr_, dim=1) * ps.ur[r]).sum(1)
        sra = torch.log1p(ps.SrA[r, d].clamp(min=0.0))
        asd = torch.log1p(ps.ASd[r, d].clamp(min=0.0))
        srasd = torch.log1p(ps.SrASd[r, d].clamp(min=0.0))
        return torch.stack([
            torch.log1p(p3),
            torch.log1p(p3 / (dr * dd + 1.0)),
            torch.log1p(ra_d * 10.0),
            torch.log1p(ra_m * 10.0),
            katz,
            cos_d,
            cos_r,
            sra,
            asd,
            srasd,
        ], dim=1)


# ---------------------------------------------------------------------------
# 4. Degree-Corrected Negative Sampling (ICML 2025, Aiyappa et al.)
# ---------------------------------------------------------------------------

class UnobsDrugNegSampler:
    """Fast GPU sampler of unobserved miRNAs (A[r, d] == 0) matched to exact drug d.

    Strictly train-only: uses ONLY the training adjacency matrix A (never inspects val/test).
    """

    def __init__(self, A: torch.Tensor):
        device = A.device
        nm, nd = A.shape
        A_bin = (A > 0.5)
        chunks = []
        offsets = []
        counts = []
        cur = 0
        for d in range(nd):
            idx = (~A_bin[:, d]).nonzero(as_tuple=False).view(-1)
            if len(idx) == 0:
                idx = torch.arange(nm, device=device)
            chunks.append(idx)
            offsets.append(cur)
            counts.append(len(idx))
            cur += len(idx)
        self.flat = torch.cat(chunks, dim=0)
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        self.counts = torch.tensor(counts, dtype=torch.long, device=device)

    def sample_for_drugs(self, d_idx: torch.Tensor) -> torch.Tensor:
        """Return one unobserved miRNA r' per drug entry in d_idx (same shape)."""
        cnt = self.counts[d_idx]
        rnd = (torch.rand(d_idx.shape, device=d_idx.device) * cnt.float()).long().clamp(max=cnt - 1)
        return self.flat[self.offsets[d_idx] + rnd]


def dc_reweight_bce(
    logits: torch.Tensor,
    y: torch.Tensor,
    deg_d_q: torch.Tensor,
    power: float = 1.0,
    min_w: float = 0.25,
    max_w: float = 4.0,
) -> torch.Tensor:
    """Importance-reweight frozen negatives by drug degree so popular-drug FPs match pos degree."""
    per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    w = torch.ones_like(y)
    neg_mask = y < 0.5
    if neg_mask.any():
        raw = (deg_d_q[neg_mask] + 1.0).pow(power)
        raw = raw / raw.mean().clamp(min=1e-6)
        raw = raw.clamp(min=min_w, max=max_w)
        raw = raw / raw.mean().clamp(min=1e-6)
        w[neg_mask] = raw
    return (per * w).mean()


# ---------------------------------------------------------------------------
# 5. SCBoost Residual Orthogonalization & HGEN Logit Decorrelation
# ---------------------------------------------------------------------------

def _zscore_1d(x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean()
    return xc / xc.std().clamp(min=1e-6)


def scboost_ortho_loss(
    main_out: torch.Tensor,
    bio_out: torch.Tensor,
    y: torch.Tensor,
    z_dm: torch.Tensor,
    z_dd: torch.Tensor,
    include_deg: bool = True,
    ridge: float = 1e-3,
) -> torch.Tensor:
    """SCBoost: project residual r = y - p_main onto orthogonal complement of [1, main_out, deg]."""
    with torch.no_grad():
        m_det = main_out.detach()
        p_main = torch.sigmoid(m_det)
        r = y - p_main
        cols = [torch.ones_like(m_det), _zscore_1d(m_det)]
        if include_deg:
            cols.extend([z_dd, z_dm])
        S = torch.stack(cols, dim=1)  # [N, K]
        k = S.shape[1]
        reg = ridge * torch.eye(k, device=S.device, dtype=S.dtype)
        reg[0, 0] = 0.0
        coef = torch.linalg.solve(S.t() @ S + reg, S.t() @ r)
        r_orth = r - S @ coef
        y_sc = (p_main + r_orth).clamp(1e-4, 1.0 - 1e-4)
    return F.binary_cross_entropy_with_logits(main_out.detach() + bio_out, y_sc)


def logit_decorr_loss(
    bio_out: torch.Tensor,
    main_out: torch.Tensor,
    z_dd: torch.Tensor,
    z_dm: torch.Tensor,
) -> torch.Tensor:
    """HGEN-style squared Pearson correlation penalty between bio_out and (main_out, degrees)."""
    def _sq_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ac = a - a.mean()
        bc = b - b.mean()
        num = (ac * bc).sum()
        den = (ac.norm() * bc.norm()).clamp(min=1e-6)
        return (num / den).pow(2)

    m_det = main_out.detach()
    return 0.5 * _sq_corr(bio_out, m_det) + 0.35 * _sq_corr(bio_out, z_dd) + 0.15 * _sq_corr(bio_out, z_dm)


# ---------------------------------------------------------------------------
# 6. Within-Drug ListNet (NerLTR-DTA)
# ---------------------------------------------------------------------------

class WithinDrugListNet:
    """Vectorized per-drug ListNet cross-entropy on frozen training pairs."""

    def __init__(self, pairs: torch.Tensor, y: torch.Tensor, tau: float = 1.0):
        self.tau = float(tau)
        device = pairs.device
        drugs = pairs[1]
        uniq = torch.unique(drugs)
        groups = []
        for d in uniq.tolist():
            idx = (drugs == d).nonzero(as_tuple=False).view(-1)
            ys = y[idx]
            n_pos = (ys > 0.5).sum().item()
            if 0 < n_pos < len(idx):
                groups.append(idx)
        self.n_groups = len(groups)
        if self.n_groups == 0:
            self.idx_mat = None
            return
        max_len = max(len(g) for g in groups)
        idx_mat = torch.zeros((self.n_groups, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((self.n_groups, max_len), dtype=torch.bool, device=device)
        q_mat = torch.zeros((self.n_groups, max_len), dtype=torch.float, device=device)
        for i, g in enumerate(groups):
            L = len(g)
            idx_mat[i, :L] = g
            mask[i, :L] = True
            yg = y[g]
            q_mat[i, :L] = yg / yg.sum().clamp(min=1.0)
        self.idx_mat = idx_mat
        self.mask = mask
        self.q_mat = q_mat

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if self.idx_mat is None:
            return logits.sum() * 0.0
        s = logits[self.idx_mat] / self.tau
        s = s.masked_fill(~self.mask, -1e9)
        log_p = F.log_softmax(s, dim=1)
        return -(self.q_mat * log_p).sum(dim=1).mean()


def within_drug_listnet_from_pos_neg(
    pos_logits: torch.Tensor,
    pos_drugs: torch.Tensor,
    neg_logits: torch.Tensor,
    neg_drugs: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    """ListNet over each drug's positives combined with freshly sampled unobserved negatives."""
    # Concatenate pos and neg, then group by drug via padded tensor
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    drugs = torch.cat([pos_drugs, neg_drugs], dim=0)
    y = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
    # Sort by drug id so each drug is a contiguous slice
    order = torch.argsort(drugs)
    s_sorted = logits[order] / tau
    d_sorted = drugs[order]
    y_sorted = y[order]
    uniq, counts = torch.unique_consecutive(d_sorted, return_counts=True)
    # Vectorized segmented log-softmax using max length padding
    max_len = int(counts.max().item())
    n_g = len(uniq)
    device = logits.device
    starts = torch.cumsum(counts, dim=0) - counts
    pos_in_grp = torch.arange(len(s_sorted), device=device) - torch.repeat_interleave(starts, counts)
    grp_id = torch.repeat_interleave(torch.arange(n_g, device=device), counts)
    s_mat = torch.full((n_g, max_len), -1e9, device=device, dtype=logits.dtype)
    y_mat = torch.zeros((n_g, max_len), device=device, dtype=logits.dtype)
    s_mat[grp_id, pos_in_grp] = s_sorted
    y_mat[grp_id, pos_in_grp] = y_sorted
    pos_sum = y_mat.sum(dim=1)
    valid = (pos_sum > 0.5) & (pos_sum < counts.float() - 0.5)
    if not valid.any():
        return logits.sum() * 0.0
    q_mat = y_mat[valid] / pos_sum[valid].unsqueeze(1)
    log_p = F.log_softmax(s_mat[valid], dim=1)
    return -(q_mat * log_p).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# 7. PU Learning Losses (BIN-PU / nnPU / TKDE'25 PU-AUC)
# ---------------------------------------------------------------------------

def bin_pu_bce_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    epoch: int,
    warmup: int = 40,
    gamma: float = 1.0,
) -> torch.Tensor:
    """BIN-PU asymmetric PU debiasing: downweights high-confidence unlabeled negatives after warmup."""
    per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if epoch <= warmup:
        return per.mean()
    with torch.no_grad():
        p_det = torch.sigmoid(logits.detach())
        w = torch.ones_like(y)
        neg = y < 0.5
        if neg.any():
            wn = (1.0 - p_det[neg]).clamp(min=0.05).pow(gamma)
            wn = wn / wn.mean().clamp(min=1e-6)
            w[neg] = wn
    return (per * w).mean()


def nnpu_bce_loss(logits: torch.Tensor, y: torch.Tensor, pi: float = 0.05) -> torch.Tensor:
    """Class-balanced non-negative PU risk (reduces to balanced BCE when pi=0)."""
    pos = y > 0.5
    neg = ~pos
    if not pos.any() or not neg.any():
        return F.binary_cross_entropy_with_logits(logits, y)
    r_p_pos = F.binary_cross_entropy_with_logits(logits[pos], torch.ones_like(logits[pos]))
    r_p_neg = F.binary_cross_entropy_with_logits(logits[pos], torch.zeros_like(logits[pos]))
    r_u_neg = F.binary_cross_entropy_with_logits(logits[neg], torch.zeros_like(logits[neg]))
    r_n = (r_u_neg - pi * r_p_neg) / max(1.0 - pi, 1e-4)
    return 0.5 * r_p_pos + 0.5 * torch.clamp(r_n, min=0.0)


def pu_auc_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    margin: float = 0.6,
    n_neg: int = 32,
    aux_weight: float = 0.5,
) -> torch.Tensor:
    """BCE + TKDE'25/AUCM pairwise squared-margin PU-AUC surrogate on probabilities."""
    base = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    p_pos, p_neg = p[y > 0.5], p[y < 0.5]
    if len(p_pos) == 0 or len(p_neg) == 0:
        return base
    idx = torch.randint(0, len(p_neg), (len(p_pos), n_neg), device=logits.device)
    diff = p_pos.unsqueeze(1) - p_neg[idx]
    aucm = F.relu(margin - diff).pow(2).mean()
    return base + aux_weight * aucm
