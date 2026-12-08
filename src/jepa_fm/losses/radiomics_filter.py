import numpy as np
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
    """PredictedMSE above a delta radiomics floor; plain (no-predictor) MSE below it.

    The floor is absolute and cohort-wide"""

    def __init__(
        self,
        *,
        min_delta_rms_percentile: float = 50.0,
        min_delta_rms: float | None = None,
        similar_as_same_lesion: bool = True,
        exclude_zero_delta_rms: bool = True,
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
        self.min_delta_rms = min_delta_rms
        self.similar_as_same_lesion = bool(similar_as_same_lesion)
        self.exclude_zero_delta_rms = bool(exclude_zero_delta_rms)
        self.branches: dict[str, torch.Tensor] = {}
        self.above_floor_fraction = 0.0

    def resolve_floor(self, features: torch.Tensor | np.ndarray) -> float:
        """min_delta_rms` calculated from cohort percentile of ||r_i - r_j|| / sqrt(F)"""
        if features is None:
            raise ValueError("resolve_floor needs the cohort radiomics features")
        self.min_delta_rms = delta_rms_quantile(
            torch.as_tensor(features), self.min_delta_rms_percentile / 100
        )
        return self.min_delta_rms

    def forward(
        self,
        z: torch.Tensor,
        *,
        latents: torch.Tensor,
        features: torch.Tensor,
        predictor: torch.nn.Module,
        projector: torch.nn.Module,
        indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if predictor is None:
            raise ValueError(
                "predicted_mse needs a predictor: set `predictor` in the config"
            )
        n_lesions, n_views = latents.shape[:2]
        a, b = indices if indices is not None else pair_indices(
            n_lesions, n_views, self.pairs, self.order, latents.device
        )
        if a.numel() == 0:
            raise ValueError(
                f"no pairs for {self.pairs} with B={n_lesions}, V={n_views}: "
                "diff_lesion needs 2+ lesions per batch"
            )
        flat = latents.flatten(0, 1).float()
        delta = features[b // n_views] - features[a // n_views]  # r_target - r_context
        if self.min_delta_rms is None:
            raise RuntimeError(
                "min_delta_rms is unresolved: call resolve_floor(features) before training"
            )
        rms = delta.pow(2).mean(dim=-1).sqrt()
        if self.exclude_zero_delta_rms:  # assumes zero delta is a duplicate row
            nonzero = rms > 0
            torch._assert(nonzero.any(), "no pair to score: every radiomics delta is zero")
            a, b, delta, rms = a[nonzero], b[nonzero], delta[nonzero], rms[nonzero]
        keep = rms >= self.min_delta_rms
        self.above_floor_fraction = float(keep.float().mean())  # of the scored pairs
        w_predict = keep.to(flat.dtype)
        w_similar = (~keep).to(flat.dtype) * self.similar_as_same_lesion
        n = w_predict.sum() + w_similar.sum()
        torch._assert(
            n > 0,
            "no pair to score: every delta is below min_delta_rms and similar_as_same_lesion is false",
        )
        self.n = int(n)  # logged as pairs/scored
        predicted, target = projector(
            torch.cat([predictor(flat[a], delta), flat[b]])
        ).chunk(2)
        # TODO: different projector for each loss
        above = (predicted - target).pow(2).mean(dim=-1)
        left, right = projector(torch.cat([flat[a], flat[b]])).chunk(2)
        below = (left - right).pow(2).mean(dim=-1)
        self.branches = {
            "predict": (w_predict * above).sum() / n,
            "similar": (w_similar * below).sum() / n,
        }
        return torch.stack(tuple(self.branches.values())).sum(dim=0)
