"""Pixel: a ~10M-parameter reasoning-oriented language model (research prototype).

Submodules are intentionally not imported here, so ``import pixel.model`` never
drags in the training stack.
"""

__version__ = "0.0.1"

__all__ = [
    "config",
    "data",
    "evaluate",
    "generate",
    "model",
    "runtime",
    "train",
]
