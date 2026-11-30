import torch
from torch.utils.data import Sampler


class PairPatchSampler(Sampler[list[int]]):
    """Lesion-set batches, random at each epoch"""

    def __init__(self, n_lesions: int, lesions_per_batch: int, seed: int = 0):
        self.n_lesions = n_lesions
        self.lesions_per_batch = lesions_per_batch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n, size = self.n_lesions, self.lesions_per_batch
        return n // size + (n % size >= 2)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        order = torch.randperm(self.n_lesions, generator=generator).tolist()
        for start in range(0, self.n_lesions, self.lesions_per_batch):
            batch = order[start : start + self.lesions_per_batch]
            if len(batch) >= min(2, self.lesions_per_batch):
                yield batch
