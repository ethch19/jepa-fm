import torch

from jepa_fm.losses.composite import LossTerm


class SIGReg(LossTerm):
    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 256,
        weight: float = 1.0,
        warmup_steps: int = 0,
    ):
        super().__init__(weight, warmup_steps)
        self.num_proj = num_proj

        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, z: torch.Tensor, **ctx) -> torch.Tensor:
        """(B, V, C) -> (1, B*V, C): every lesion x view latent is one sample, so the empirical CF is averaged over B*V points instead of B per view.

        Pooling provides less noisy estimate, more is averaged at the end
        """
        proj = z.transpose(0, 1).float().reshape(1, -1, z.size(-1))  # fp32
        a = torch.randn(
            proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype
        )
        a = a.div_(a.norm(p=2, dim=0))

        x_t = (proj @ a).unsqueeze(-1) * self.t  # (1, B*V, P, knots)
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)  # (1, P)
        return statistic.mean()  # average over projections

        # TODO: views of each lesion/sample averaged over for each SIGReg (within each batch), then average the SIGReg across the batch
