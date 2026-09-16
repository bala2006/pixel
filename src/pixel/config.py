"""Typed configuration: TOML in, validated frozen dataclasses out.

Deliberately small: one file per experiment, no config inheritance DSL, no
nested groups. Unknown keys are rejected so typos fail loudly instead of
silently training the wrong model.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping

#: Label value ignored by the cross-entropy loss (padding / unlabelled positions).
#: Lives here because both ``model`` and ``data`` depend on ``config`` but not
#: on each other.
IGNORE_INDEX = -100


class ConfigError(ValueError):
    """Raised when a config file is malformed or internally inconsistent."""


def _reject_unknown(section: str, data: Mapping[str, Any], cls: type) -> None:
    known = {f.name for f in fields(cls)}
    extra = sorted(set(data) - known)
    if extra:
        raise ConfigError(
            f"unknown key(s) in [{section}]: {', '.join(extra)}; "
            f"known keys: {', '.join(sorted(known))}"
        )


def _build(cls: type, section: str, data: Mapping[str, Any] | None):
    data = dict(data or {})
    _reject_unknown(section, data, cls)
    try:
        return cls(**data)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"invalid [{section}]: {exc}") from exc


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    max_seq_len: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 32
    ffn_hidden: int = 2240
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    param_budget: int = 10_000_000
    param_tolerance: int = 0

    # Feed-forward selection. "dense" is the control; "moe" is the sparse
    # variant from the PRD (fine-grained experts + one shared expert).
    ffn_type: str = "dense"
    n_experts: int = 8
    top_k: int = 2
    expert_hidden: int = 128
    shared_expert: bool = True
    shared_hidden: int = 256
    # Step size for the loss-free load-balancing bias (0 disables it).
    router_bias_gamma: float = 1e-3

    def validate(self) -> None:
        if self.n_heads * self.head_dim != self.d_model:
            raise ConfigError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim} = "
                f"{self.n_heads * self.head_dim}) must equal d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ConfigError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ConfigError(f"head_dim ({self.head_dim}) must be even for RoPE")
        for name in ("vocab_size", "max_seq_len", "d_model", "n_layers", "ffn_hidden"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.param_budget < 1:
            raise ConfigError("param_budget must be >= 1")
        if self.param_tolerance < 0:
            raise ConfigError("param_tolerance must be >= 0")

        if self.ffn_type not in ("dense", "moe"):
            raise ConfigError(f"ffn_type must be 'dense' or 'moe', got {self.ffn_type!r}")
        if self.ffn_type == "moe":
            if self.n_experts < 2:
                raise ConfigError(f"n_experts must be >= 2, got {self.n_experts}")
            if not 1 <= self.top_k <= self.n_experts:
                raise ConfigError(
                    f"top_k ({self.top_k}) must be in [1, n_experts ({self.n_experts})]"
                )
            if self.expert_hidden < 1:
                raise ConfigError("expert_hidden must be >= 1")
            if self.shared_expert and self.shared_hidden < 1:
                raise ConfigError("shared_hidden must be >= 1")
        if self.router_bias_gamma < 0:
            raise ConfigError("router_bias_gamma must be >= 0")


@dataclass(frozen=True)
class DataConfig:
    data_dir: str = "data/v0"
    batch_size: int = 8
    pad_id: int = 0
    seed: int = 1234
    # Sequence packing is on by default: it measured 2.2x faster than padded
    # document windows at identical VRAM (100.7k vs 45.6k tok/s on the RTX 4050)
    # while still never letting a label cross a document boundary.
    pack: bool = True

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        if self.pad_id < 0:
            raise ConfigError("pad_id must be >= 0")


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 100
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 10
    grad_clip: float = 1.0
    grad_accum: int = 1
    eval_interval: int = 50
    eval_batches: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 50
    device: str = "auto"
    amp: bool = False
    amp_dtype: str = "bf16"
    seed: int = 42
    out_dir: str = "runs"

    def validate(self) -> None:
        if self.steps < 0:
            raise ConfigError("steps must be >= 0")
        if self.grad_accum < 1:
            raise ConfigError("grad_accum must be >= 1")
        if self.warmup_steps < 0:
            raise ConfigError("warmup_steps must be >= 0")
        if self.eval_batches < 1:
            raise ConfigError("eval_batches must be >= 1")
        if self.checkpoint_interval < 1:
            raise ConfigError("checkpoint_interval must be >= 1")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ConfigError("min_lr_ratio must be in [0, 1]")
        if self.amp_dtype not in ("bf16", "fp16"):
            raise ConfigError(f"amp_dtype must be 'bf16' or 'fp16', got {self.amp_dtype!r}")
        if self.amp and self.device == "cpu":
            raise ConfigError("amp requires a CUDA device; set amp = false for CPU runs")

    @property
    def amp_torch_dtype(self):
        import torch

        return torch.bfloat16 if self.amp_dtype == "bf16" else torch.float16


@dataclass(frozen=True)
class Config:
    experiment_id: str = "PX-000"
    run_id: str = "r01"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if not self.experiment_id:
            raise ConfigError("experiment_id must be non-empty")
        if not self.run_id:
            raise ConfigError("run_id must be non-empty")
        self.model.validate()
        self.data.validate()
        self.train.validate()
        if self.data.pad_id >= self.model.vocab_size:
            raise ConfigError(
                f"pad_id ({self.data.pad_id}) must be < vocab_size ({self.model.vocab_size})"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def run_name(self) -> str:
        return f"{self.experiment_id}-seed{self.train.seed}-{self.run_id}"

    def with_overrides(self, **overrides: Any) -> "Config":
        """Shallow overrides applied to top-level or one level of nesting.

        Accepts e.g. ``steps=5`` (train) or ``train=dict(steps=5)``.
        """
        nested: dict[str, dict[str, Any]] = {}
        flat: dict[str, Any] = {}
        for key, value in overrides.items():
            if value is None:
                continue
            if isinstance(value, Mapping):
                nested[key] = dict(value)
            else:
                flat[key] = value

        for section, values in nested.items():
            if section not in {"model", "data", "train"}:
                raise ConfigError(f"cannot override unknown section '{section}'")
            current = getattr(self, section)
            _reject_unknown(section, values, type(current))
            flat[section] = replace(current, **values)
        return replace(self, **flat)


def check_param_budget(n_params: int, model: ModelConfig) -> None:
    """Fail loudly when a model exceeds its configured parameter budget."""
    limit = model.param_budget + model.param_tolerance
    if n_params > limit:
        raise ConfigError(
            f"parameter budget exceeded: {n_params:,} > {limit:,} "
            f"(budget {model.param_budget:,} + tolerance {model.param_tolerance:,}). "
            "Raise param_budget or param_tolerance explicitly to override."
        )


def load_config(path: str | Path, **overrides: Any) -> Config:
    """Load and validate a TOML experiment config."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    _reject_unknown("config", raw, Config)
    cfg = Config(
        experiment_id=raw.get("experiment_id", "PX-000"),
        run_id=raw.get("run_id", "r01"),
        model=_build(ModelConfig, "model", raw.get("model")),
        data=_build(DataConfig, "data", raw.get("data")),
        train=_build(TrainConfig, "train", raw.get("train")),
    )
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    cfg.validate()
    return cfg


def resolve_device(spec: str) -> str:
    """Turn 'auto' into a concrete device string."""
    import torch

    if spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise ConfigError(f"device '{spec}' requested but CUDA is not available")
    return spec
