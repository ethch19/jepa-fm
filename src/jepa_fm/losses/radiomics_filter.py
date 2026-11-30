import torch

from jepa_fm.losses.predicted_mse import PredictedMSE
from jepa_fm.losses.utils import pair_indices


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


class FlooredPredictedMSE(PredictedMSE):
    """PredictedMSE above a delta radiomics floor (percentile). No-predictor latent MSE if below it."""

    def __init__(
        self,
        *,
        min_delta_rms_percentile: float = 0.0,
        similar_as_same_lesion: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not isinstance(min_delta_rms_percentile, (int, float)) or isinstance(
            min_delta_rms_percentile, bool
        ):
            raise TypeError(
                "min_delta_rms_percentile must be a percentile in [0, 100], "
                f"got {min_delta_rms_percentile!r}"
            )
        if not 0.0 <= min_delta_rms_percentile <= 100.0:
            raise ValueError(
                "min_delta_rms_percentile must be a percentile in [0, 100], "
                f"got {min_delta_rms_percentile}"
            )
        self.min_delta_rms_percentile = min_delta_rms_percentile
        self.similar_as_same_lesion = bool(similar_as_same_lesion)
        self.branches: dict[str, torch.Tensor] = {}

    def forward(
        self,
        z: torch.Tensor,
        *,
        latents: torch.Tensor,
        features: torch.Tensor,
        predictor: torch.nn.Module,
        projector: torch.nn.Module,
    ) -> torch.Tensor:
        if predictor is None:
            raise ValueError(
                "predicted_mse needs a predictor: set `predictor` in the config"
            )
        n_lesions, n_views = latents.shape[:2]
        a, b = pair_indices(n_lesions, n_views, self.pairs, self.order, latents.device)
        if a.numel() == 0:
            raise ValueError(
                f"no pairs for {self.pairs} with B={n_lesions}, V={n_views}: "
                "diff_lesion needs 2+ lesions per batch"
            )
        flat = latents.flatten(0, 1).float()
        delta = features[b // n_views] - features[a // n_views]  # r_target - r_context
        rms = delta.pow(2).mean(dim=-1).sqrt()
        keep = rms >= torch.quantile(rms, self.min_delta_rms_percentile / 100)
        w_predict = keep.to(flat.dtype)
        w_similar = (~keep).to(flat.dtype) * self.similar_as_same_lesion
        n = w_predict.sum() + w_similar.sum()
        torch._assert(
            n > 0,
            "no pair to score: every delta is below the percentile floor and "
            "similar_as_same_lesion is false",
        )
        predicted, target = projector(
            torch.cat([predictor(flat[a], delta), flat[b]])
        ).chunk(2)
        above = (predicted - target).pow(2).mean(dim=-1)
        left, right = projector(torch.cat([flat[a], flat[b]])).chunk(2)
        below = (left - right).pow(2).mean(dim=-1)
        self.branches = {
            "predict": (w_predict * above).sum() / n,
            "similar": (w_similar * below).sum() / n,
        }
        return sum(self.branches.values())
