import torch
from torch.utils.data import Sampler


class PreBatchSampler(Sampler[list[int]]):
    """The batch list: its own order at epoch 0, a seeded permutation after"""

    def __init__(
        self, batches: list[list[int]], kinds: list[str] | None, seed: int = 0
    ):
        self.batches = batches
        self.kinds = kinds
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.batches)

    def kind(self, index: int) -> str | None:
        """The kind of batch row `index`; `None` when the batches carry no kind"""
        return None if self.kinds is None else self.kinds[index]

    def kind_at(self, position: int) -> str | None:
        """The kind of the row this epoch yields at iteration position"""
        return None if self.kinds is None else self.kinds[self._order()[position]]

    def _order(self) -> list[int]:
        if self.epoch == 0:
            return list(range(len(self.batches)))
        generator = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        return torch.randperm(len(self.batches), generator=generator).tolist()

    def __iter__(self):
        for row in self._order():
            yield self.batches[row]
