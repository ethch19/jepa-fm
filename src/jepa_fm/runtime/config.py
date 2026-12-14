from dataclasses import dataclass, field
from jepa_fm.data.utils import VoxelFormat
from typing import Any

@dataclass
class ModelConfig:
    _target_: str
    in_chans: int
    drop_path_rate: float
    checkpoint_blocks: bool
    # ==== fine-tune only ====
    checkpoint: str | None = None
    backbone: Any = None 
    method: str = "stage" # `full` or `stage` for fine-tune method
    unfreeze: Any = "layer4.2" # dotted path of the trainable stage(s), one name or a list
    checkpoint_prefix: str | None = None # state-dict key prefix. set to None = auto-detect
    feature_dim: int | None = None # width the head consumes
    head: str = "none" # none, linear, mlp
    head_activation: str = "none" # only if head = mlp. set to none or gelu
    reinit_blocks: int = 0 # stage method: re-init the last N blocks

@dataclass
class DataConfig:
    lesions: str
    features: str
    voxel_format: VoxelFormat
    crop_size: list[int]
    views: int
    batches: str | None = None

@dataclass
class OptimConfig:
    _target_: str
    lr: float
    weight_decay: float
    lr_pretrained: float | None = None 

@dataclass
class SchedulerConfig:
    warmup_steps: int
    min_lr_ratio: float

@dataclass
class ProjectorConfig:
    _target_: str
    in_dim: int
    hidden_dim: int
    out_dim: int

@dataclass
class PredictorConfig:
    _target_: str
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
    _target_: str
    _recursive_: bool
    terms: dict[str, Any]
    kinds: dict[str, list[str]] | None = None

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
    _recursive_: bool
    spaces: list[str] # enc, proj
    samples: int | None
    every_n_ckpt: int
    group_by: str | None # null = all, dataset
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
    freeze_encoder_epochs: int = 0

@dataclass
class LoaderConfig:
    persistent_workers: bool
    prefetch_factor: int
    pin_memory: bool

@dataclass
class EvalsConfig:
    enabled: bool = False
    config_dir: str = "config/evals/tasks"
    tasks: list[str] = field(default_factory=list)
    checkpoints: int | str = 1
    cache_dir: str | None = None
    split_dir: str | None = None
    batch_size: int = 8
    num_workers: int = 8
    recompute_cache: bool = False
    mlflow_experiment: str = "jepa-fm-eval"
    stats: dict[str, int] = field(default_factory=dict)
    linear_probe: dict[str, Any] | None = None
    finetune: dict[str, Any] | None = None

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
    evals: EvalsConfig = field(default_factory=EvalsConfig)
    experiment: Any | None = None