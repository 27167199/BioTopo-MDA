"""Training-only Sinkhorn optimal-transport views for OT alignment."""
import torch
import torch.nn.functional as F


def _sinkhorn_cost(x, y, eps=0.05, iters=10):
    """Entropic OT cost between two empirical distributions (uniform weights)."""
    n, m = x.shape[0], y.shape[0]
    # cosine distance in [0, 2], normalized embeddings
    c = (1.0 - x @ y.t()).clamp(min=0.0)
    log_k = -c / eps
    log_a = torch.full((n,), -torch.log(torch.tensor(float(n), device=x.device)), device=x.device)
    log_b = torch.full((m,), -torch.log(torch.tensor(float(m), device=y.device)), device=y.device)
    u = torch.zeros(n, device=x.device)
    v = torch.zeros(m, device=x.device)
    for _ in range(iters):
        u = log_a - torch.logsumexp(log_k + v[None, :], dim=1)
        v = log_b - torch.logsumexp(log_k + u[:, None], dim=0)
    plan = torch.exp(log_k + u[:, None] + v[None, :])
    return (plan * c).sum()


def sinkhorn_divergence(x, y, eps=0.05, iters=10):
    """Debiased Sinkhorn divergence (non-negative, zero when distributions match)."""
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    xy = _sinkhorn_cost(x, y, eps, iters)
    xx = _sinkhorn_cost(x, x, eps, iters)
    yy = _sinkhorn_cost(y, y, eps, iters)
    return xy - 0.5 * (xx + yy)


def view_alignment_loss(views, eps=0.05, iters=10):
    """Average Sinkhorn divergence across all distinct view pairs."""
    loss = views[0].new_zeros(())
    n = 0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            loss = loss + sinkhorn_divergence(views[i], views[j], eps, iters)
            n += 1
    return loss / max(1, n)
