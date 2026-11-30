import torch


def pairwise_rms_z(features: torch.Tensor) -> torch.Tensor:
    """Pairwise RMS distance between rows of (n, F) features, scaled by square root of F"""
    n_bad = int((~torch.isfinite(features)).sum())
    if n_bad:
        raise ValueError(f"features contain {n_bad} non-finite entries (NaN or inf)")

    x = features.float()
    f = x.shape[-1]

    sq = (x * x).sum(-1)
    d2 = (sq[:, None] + sq[None, :] - 2 * x @ x.T).clamp_min_(0)
    d2.sqrt_().div_(f**0.5)
    d2.fill_diagonal_(0)
    return d2


def delta_rms_quantile(features: torch.Tensor, q: float) -> float:
    d = pairwise_rms_z(features)
    n = d.shape[0]
    rows, cols = torch.triu_indices(n, n, offset=1)
    return torch.quantile(d[rows, cols], q).item()
