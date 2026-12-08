from dataclasses import dataclass
from jepa_fm.data.utils import PairOrder, PairType, VoxelFormat
from typing import Literal, Any

@dataclass
class ModelConfig:
    in_chans: int
    drop_path_rate: float
    checkpoint_blocks: bool

@dataclass
class PairConfig:
    path: str | None
    mode: PairType
    order: PairOrder

@dataclass
class DataConfig:
    meta_path: str
    voxel_format: VoxelFormat
    crop_size: list[int]
    views: int
    pairs: PairConfig | None

@dataclass
class OptimConfig:
    lr: float
    weight_decay: float

@dataclass
class SchedulerConfig:
    warmup_steps: int
    min_lr_ratio: float

@dataclass
class ProjectorConfig:
    in_dim: int
    hidden_dim: int
    out_dim: int

@dataclass
class PredictorConfig:
    dim: int
    depth: int
    hidden_dim: int
    cond_hidden_dim: int

@dataclass
class BaseLossTermConfig:
    weight: float = 1.0
    warmup_steps: int = 0

# @dataclass
# class LatentMSEConfig(BaseLossTermConfig):
#     pairs: PairType = PairType.SAME_LESION
#     order: PairOrder = PairOrder.COMBINATION

# @dataclass
# class FlooredPredictedMSEConfig(BaseLossTermConfig):
#     pairs: PairType = PairType.DIFF_LESION
#     order: PairOrder = PairOrder.COMBINATION
#     min_delta_rms_percentile: float = 10.0
#     min_delta_rms: float | None = None
#     similar_as_same_lesion: bool = True
#     exclude_zero_delta_rms: bool = True

# @dataclass
# class SIGRegConfig(BaseLossTermConfig):
#     knots: int = 17
#     num_proj: int = 256

# LossTermConfig = (
#     LatentMSEConfig
#     | FlooredPredictedMSEConfig
#     | SIGRegConfig
# )

@dataclass
class LossConfig:
    terms: dict[str, Any]

# @dataclass
# class RankMeConfig:
#     eps: float

# @dataclass
# class UniformConfig:
#     num_pairs: int
#     seed: int

# @dataclass
# class VarianceConfig:
#     top_k: int
#     dead_std: float

# MetricConfig = (RankMeConfig | UniformConfig | VarianceConfig)

@dataclass
class ProbeConfig:
    spaces: list[Literal["enc", "proj"]]
    samples: int | None
    every_n_ckpt: int
    group_by: Literal["dataset"] | None
    metrics: dict[str, Any]

@dataclass
class TrainerConfig:
    lesions_per_batch: int # indirect batch_size
    num_workers: int
    epochs: int
    log_every: int # steps
    max_grad_norm: float # clipped on all dimensions
    torch_compile: bool
    term_grad_norms: bool # require torch_compile: false
    ckpt_interval: int # epochs
    keep_last: int # number of ckpts to keep
    resume_from: str | None # path to ckpt to continue from

@dataclass
class LoaderConfig:
    persistent_workers: bool
    prefetch_factor: int
    pin_memory: bool

# == YAML CONFIG ==
@dataclass
class LeJepaConfig:
    run_name: str
    seed: int
    model: ModelConfig
    data: DataConfig
    optim: OptimConfig
    scheduler: SchedulerConfig
    projector: ProjectorConfig
    predictor: PredictorConfig | None
    loss: LossConfig
    probe: ProbeConfig
    trainer: TrainerConfig
    loader: LoaderConfig
    experiment: Any | None = None