from dataclasses import dataclass,asdict
import json
from pathlib import Path

@dataclass(frozen=True)
class TrainConfig:
    vocab:int=65536
    microbatch:int=8
    sequence_length:int=128
    learning_rate:float=2e-4
    seed:int=42
    fused_adamw:bool=False
    resident_cache:bool=False
    reduced_loss:bool=False
    checkpoint_interval_steps:int=20
    max_vram_gib:float=13.
    def __post_init__(self):
        if self.microbatch<=0 or self.sequence_length<=1 or self.vocab!=65536 or self.checkpoint_interval_steps<=0 or self.learning_rate<=0:
            raise ValueError("Invalid prototype training config")
        if self.reduced_loss:
            raise ValueError("Reduced loss pending Test 7 acceptance")
    @classmethod
    def load(cls,path):
        return cls(**json.loads(Path(path).read_text()))
    def dict(self):return asdict(self)
