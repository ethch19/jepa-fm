from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from jepa_fm.models import ConditionedPredictor, Projector
from jepa_fm.models.utils import global_average_pooling


@torch.no_grad()
def extract_embeddings(
    net: torch.nn.Module,
    projector: Projector,
    pred_projector: Projector,
    predictor: ConditionedPredictor | None,
    loader: DataLoader,
    spaces: Sequence[str],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> tuple[dict[str, Tensor], list[str]]:
    net.eval()
    projector.eval()
    pred_projector.eval()
    if predictor is not None:
        predictor.eval()
    latents: list[Tensor] = []
    labels: list[str] = []
    for imgs, _, dataset, _ in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            latents.append(
                global_average_pooling(net, imgs.to(device, non_blocking=True))[:, 0]
            )
        labels.extend(dataset)

    z = torch.cat(latents).float().cpu()
    z_device = z.to(device)
    matrices = {"enc": z}
    if "proj" in spaces or "pred_proj" in spaces:
        proj = projector(z_device)
        matrices["proj"] = proj.float().cpu()
        if "pred_proj" in spaces:
            if predictor is None:
                raise ValueError(
                    "pred_proj needs a predictor: set `predictor` in the config"
                )
            cond_dim = next(predictor.cond_enc.parameters()).shape[1]
            cond = torch.zeros(z.shape[0], cond_dim, device=device)
            matrices["pred_proj"] = pred_projector(
                predictor(proj, cond)
            ).float().cpu()

    unknown = set(spaces) - set(matrices)
    if unknown:
        raise ValueError(
            f"unknown probe space(s) {sorted(unknown)}; "
            "use 'enc', 'proj' and/or 'pred_proj'"
        )
    return {space: matrices[space] for space in spaces}, labels


def group_rows(labels: Sequence[str], group_by: str | None) -> dict[str, list[int]]:
    if group_by in (None, "all"):
        return {"all": list(range(len(labels)))}
    if group_by != "dataset":
        raise ValueError(f"group_by must be null, 'all' or 'dataset', got {group_by!r}")

    groups: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    return groups
