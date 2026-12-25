"""Training objectives for the BioTopo-MDA adapter.

``bce``       released recipe (unweighted binary cross-entropy on logits)
``wbce``      class-weighted BCE (``pos_weight`` > 1 up-weights positives)
``focal``     focal BCE (``gamma`` down-weights easy examples)
``bpr``       sampled pairwise ranking (each positive against ``n_neg`` negatives)
``bce_bpr``   BCE + ``rank_weight`` * BPR
``focal_bpr`` focal + ``rank_weight`` * BPR

The ranking terms optimise the ordering of positives above negatives directly,
which is what average precision (AUPR) measures; the pointwise terms keep the
calibration that validation-AUC checkpoint selection relies on.
"""
import torch
import torch.nn.functional as F


def bce(logits, y, pos_weight=None):
    if pos_weight is None:
        return F.binary_cross_entropy_with_logits(logits, y)
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)


def focal(logits, y, gamma=2.0, alpha=0.5):
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * y + (1.0 - p) * (1.0 - y)
    w = (alpha * y + (1.0 - alpha) * (1.0 - y)) * (1.0 - p_t).pow(gamma)
    return (w * ce).mean()


def bpr(logits, y, n_neg=32, generator=None):
    pos, neg = logits[y > 0.5], logits[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.sum() * 0.0
    idx = torch.randint(0, len(neg), (len(pos), n_neg), device=logits.device, generator=generator)
    return -F.logsigmoid(pos.unsqueeze(1) - neg[idx]).mean()


def make_loss(name, pos_weight=None, gamma=2.0, rank_weight=0.2, n_neg=32):
    def criterion(logits, y):
        if name == "bce":
            return bce(logits, y, pos_weight)
        if name == "wbce":
            return bce(logits, y, pos_weight if pos_weight is not None else 1.0)
        if name == "focal":
            return focal(logits, y, gamma)
        if name == "bpr":
            return bpr(logits, y, n_neg)
        if name == "bce_bpr":
            return bce(logits, y, pos_weight) + rank_weight * bpr(logits, y, n_neg)
        if name == "focal_bpr":
            return focal(logits, y, gamma) + rank_weight * bpr(logits, y, n_neg)
        raise ValueError(name)
    return criterion
