"""Tokenization, token shards, window sampling and batch assembly.

Reads prebuilt token data only. Downloading, cleaning and tokenizer fitting are
offline jobs in ``scripts/prepare.py``; nothing here touches the network.

V0 correctness rule: a training window never crosses a document boundary. That
costs some padding utilization, which is an accepted trade at this scale.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from .config import IGNORE_INDEX

# -- tokenizer -------------------------------------------------------------

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
NUM_SPECIAL = 4
BYTE_OFFSET = NUM_SPECIAL
NUM_BYTE_TOKENS = 256
FIRST_MERGE_ID = BYTE_OFFSET + NUM_BYTE_TOKENS

_PRETOKEN = re.compile(r"\S+\s*|\s+")


class ByteBPETokenizer:
    """Minimal byte-level BPE.

    Small and dependency-free, intended for v0/pilot corpora. For very large
    corpora, swap in a Rust-backed trainer behind the same ``encode``/``decode``
    interface rather than growing this class.
    """

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(NUM_BYTE_TOKENS)
        }

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    def train(self, text: str, vocab_size: int, max_merges: int | None = None) -> None:
        """Fit merges so that ``vocab_size`` is reached, or merges run out."""
        if vocab_size < FIRST_MERGE_ID + 1:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID + 1}")
        parts: list[list[int]] = [
            [BYTE_OFFSET + b for b in chunk.encode("utf-8")] for chunk in _PRETOKEN.findall(text)
        ]

        stats: Counter[tuple[int, int]] = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for index, part in enumerate(parts):
            for pair in zip(part, part[1:]):
                stats[pair] += 1
                where[pair].add(index)

        budget = vocab_size - FIRST_MERGE_ID
        if max_merges is not None:
            budget = min(budget, max_merges)

        for _ in range(budget):
            if not stats:
                break
            pair, count = max(stats.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < 2:
                break
            new_id = FIRST_MERGE_ID + len(self.merges)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            for index in list(where.get(pair, ())):
                part = parts[index]
                for old_pair in zip(part, part[1:]):
                    remaining = stats.get(old_pair, 0) - 1
                    if remaining <= 0:
                        stats.pop(old_pair, None)
                    else:
                        stats[old_pair] = remaining
                    holders = where.get(old_pair)
                    if holders is not None:
                        holders.discard(index)

                merged: list[int] = []
                position = 0
                while position < len(part):
                    if (
                        position + 1 < len(part)
                        and part[position] == pair[0]
                        and part[position + 1] == pair[1]
                    ):
                        merged.append(new_id)
                        position += 2
                    else:
                        merged.append(part[position])
                        position += 1
                parts[index] = merged

                for new_pair in zip(merged, merged[1:]):
                    stats[new_pair] = stats.get(new_pair, 0) + 1
                    where.setdefault(new_pair, set()).add(index)

            stats.pop(pair, None)
            where.pop(pair, None)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = [BYTE_OFFSET + b for b in chunk.encode("utf-8")]
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pos: int | None = None
            for position in range(len(ids) - 1):
                rank = self.merges.get((ids[position], ids[position + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pos = rank, position
            if best_pos is None:
                break
            ids = ids[:best_pos] + [best_rank] + ids[best_pos + 2 :]
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [BOS_ID] if add_bos else []
        for chunk in _PRETOKEN.findall(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        out = bytearray()
        for token in ids:
            if token < BYTE_OFFSET:
                continue
            piece = self.vocab.get(int(token))
            if piece is None:
                continue
            out.extend(piece)
        return out.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        return {
            "version": 1,
            "merges": [[int(a), int(b), int(new)] for (a, b), new in ordered],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ByteBPETokenizer":
        tokenizer = cls()
        for a, b, new in payload.get("merges", []):
            pair = (int(a), int(b))
            tokenizer.merges[pair] = int(new)
            tokenizer.vocab[int(new)] = tokenizer.vocab[pair[0]] + tokenizer.vocab[pair[1]]
        return tokenizer

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# -- token shards ----------------------------------------------------------


@dataclass(frozen=True)
class TokenShard:
    """Flat token array plus document boundaries.

    ``tokens[offsets[i]:offsets[i + 1]]`` is document ``i``.
    """

    tokens: np.ndarray
    offsets: np.ndarray

    def __post_init__(self) -> None:
        if self.offsets.ndim != 1 or self.offsets.size < 2:
            raise ValueError("offsets must be a 1-D array with at least two entries")
        if int(self.offsets[-1]) != int(self.tokens.shape[0]):
            raise ValueError("offsets[-1] must equal the token count")

    @property
    def n_docs(self) -> int:
        return int(self.offsets.size - 1)

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.shape[0])

    def doc(self, index: int) -> np.ndarray:
        return self.tokens[int(self.offsets[index]) : int(self.offsets[index + 1])]

    def doc_lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def save(self, prefix: str | Path) -> None:
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.save(prefix.with_suffix(".tokens.npy"), self.tokens)
        np.save(prefix.with_suffix(".offsets.npy"), self.offsets)

    @classmethod
    def load(cls, prefix: str | Path) -> "TokenShard":
        prefix = Path(prefix)
        tokens = np.load(prefix.with_suffix(".tokens.npy"))
        offsets = np.load(prefix.with_suffix(".offsets.npy"))
        return cls(tokens=tokens, offsets=offsets)

    @classmethod
    def from_documents(cls, documents: Sequence[Sequence[int]], dtype: str = "uint16") -> "TokenShard":
        flat: list[int] = []
        offsets = [0]
        for doc in documents:
            flat.extend(int(t) for t in doc)
            offsets.append(len(flat))
        return cls(
            tokens=np.asarray(flat, dtype=dtype),
            offsets=np.asarray(offsets, dtype=np.int64),
        )


def shard_paths(data_dir: str | Path, split: str) -> tuple[Path, Path]:
    base = Path(data_dir) / split
    return base.with_suffix(".tokens.npy"), base.with_suffix(".offsets.npy")


# -- sampling and batching -------------------------------------------------


class TokenWindowSampler:
    """Draws document-aware windows and owns the RNG.

    The sampler is the single source of randomness in the data path, so saving
    and restoring its state is what makes resumption reproducible.
    """

    def __init__(self, shard: TokenShard, block_size: int, seed: int) -> None:
        if block_size < 2:
            raise ValueError("block_size must be >= 2")
        self.shard = shard
        self.block_size = int(block_size)
        self.rng = np.random.default_rng(seed)
        self.draws = 0
        lengths = shard.doc_lengths()
        usable = np.flatnonzero(lengths >= 2)
        if usable.size == 0:
            raise ValueError("shard contains no document with at least 2 tokens")
        self._usable = usable.astype(np.int64)

    def draw(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        docs = self._usable[self.rng.integers(0, self._usable.size, size=batch_size)]
        lengths = self.shard.doc_lengths()[docs]
        span = np.maximum(0, lengths - (self.block_size + 1))
        starts = (self.rng.random(batch_size) * (span + 1)).astype(np.int64)
        self.draws += 1
        return docs.astype(np.int64), starts

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self.rng.bit_generator.state, "draws": self.draws}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("rng") is not None:
            self.rng.bit_generator.state = state["rng"]
        self.draws = int(state.get("draws", 0))

    def next_batch(self, batch_size: int, pad_id: int = PAD_ID) -> dict[str, torch.Tensor]:
        docs, starts = self.draw(batch_size)
        windows = []
        for doc_index, start in zip(docs, starts):
            begin = int(self.shard.offsets[doc_index]) + int(start)
            # Clamp to the document end: a short document must never bleed into
            # the next one. This is the whole point of document-aware sampling.
            end = min(begin + self.block_size + 1, int(self.shard.offsets[doc_index + 1]))
            windows.append(np.asarray(self.shard.tokens[begin:end], dtype=np.int64))
        return collate_windows(windows, pad_id=pad_id)


def collate_windows(windows: Sequence[np.ndarray], pad_id: int = PAD_ID) -> dict[str, torch.Tensor]:
    """Pad a batch and build next-token labels.

    Padding sits on the *right* of each sequence, so causal masking alone keeps
    real positions from attending to it; only the loss needs the ignore index.
    """
    inputs = [np.asarray(window, dtype=np.int64)[:-1] for window in windows]
    targets = [np.asarray(window, dtype=np.int64)[1:] for window in windows]
    if any(x.size == 0 for x in inputs):
        raise ValueError("every window must contain at least 2 tokens")
    width = max(int(x.size) for x in inputs)
    batch = len(inputs)

    input_ids = np.full((batch, width), int(pad_id), dtype=np.int64)
    labels = np.full((batch, width), IGNORE_INDEX, dtype=np.int64)
    for row, (x, y) in enumerate(zip(inputs, targets)):
        input_ids[row, : x.size] = x
        labels[row, : y.size] = y
    return {
        "input_ids": torch.from_numpy(input_ids),
        "labels": torch.from_numpy(labels),
    }


def load_shard(data_dir: str | Path, split: str) -> TokenShard:
    tokens_path, _ = shard_paths(data_dir, split)
    if not tokens_path.is_file():
        raise FileNotFoundError(
            f"missing {split} shard at {tokens_path}; run scripts/prepare.py first"
        )
    return TokenShard.load(Path(data_dir) / split)


def load_manifest(data_dir: str | Path) -> dict[str, Any]:
    path = Path(data_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing dataset manifest at {path}; run scripts/prepare.py")
    return json.loads(path.read_text(encoding="utf-8"))


# -- sequence packing ------------------------------------------------------


def pack_documents(shard: TokenShard, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate documents into uniform ``block_size + 1`` blocks.

    Returns ``(tokens, doc_ids)``. ``doc_ids`` records which document each token
    came from, so the collate step can mask the single label position at each
    boundary. Documents already end with EOS, so blocks never blend mid-story.

    Uniform blocks mean batches need no padding at all.
    """
    width = block_size + 1
    tokens: list[list[int]] = []
    doc_ids: list[list[int]] = []
    buffer_tokens: list[int] = []
    buffer_docs: list[int] = []
    for index in range(shard.n_docs):
        document = shard.doc(index).tolist()
        buffer_tokens.extend(document)
        buffer_docs.extend([index] * len(document))
        while len(buffer_tokens) >= width:
            tokens.append(buffer_tokens[:width])
            doc_ids.append(buffer_docs[:width])
            del buffer_tokens[:width]
            del buffer_docs[:width]
    # The trailing partial block is dropped so every block has identical width.
    if not tokens:
        raise ValueError(
            f"no document is long enough to fill a block of {width} tokens; "
            "reduce max_seq_len or use unpacked sampling"
        )
    return (
        np.asarray(tokens, dtype=shard.tokens.dtype),
        np.asarray(doc_ids, dtype=np.int64),
    )


class PackedTokenSampler:
    """Samples uniform, fully-packed blocks. Same interface as the unpacked
    sampler so training and evaluation are agnostic to the choice."""

    def __init__(self, shard: TokenShard, block_size: int, seed: int) -> None:
        if block_size < 2:
            raise ValueError("block_size must be >= 2")
        self.block_size = int(block_size)
        self.tokens, self.doc_ids = pack_documents(shard, block_size)
        self.rng = np.random.default_rng(seed)
        self.draws = 0

    @property
    def n_blocks(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def n_tokens(self) -> int:
        return self.n_blocks * (self.block_size + 1)

    def draw(self, batch_size: int) -> np.ndarray:
        rows = self.rng.integers(0, self.n_blocks, size=batch_size)
        self.draws += 1
        return rows.astype(np.int64)

    def next_batch(self, batch_size: int, pad_id: int = PAD_ID) -> dict[str, torch.Tensor]:
        rows = self.draw(batch_size)
        return collate_packed(self.tokens[rows], self.doc_ids[rows])

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self.rng.bit_generator.state, "draws": self.draws}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("rng") is not None:
            self.rng.bit_generator.state = state["rng"]
        self.draws = int(state.get("draws", 0))


def collate_packed(blocks: np.ndarray, doc_ids: np.ndarray) -> dict[str, torch.Tensor]:
    """Shift packed blocks into inputs and labels, masking document boundaries.

    Only one label per boundary is dropped, so utilization is near 100% rather
    than the ~33% the padded path achieves on short-story corpora.
    """
    inputs = blocks[:, :-1].astype(np.int64)
    # Cast before np.where: IGNORE_INDEX (-100) does not fit in the shard's
    # uint16 dtype, and numpy would raise instead of promoting.
    next_tokens = blocks[:, 1:].astype(np.int64)
    same_document = doc_ids[:, :-1] == doc_ids[:, 1:]
    labels = np.where(same_document, next_tokens, IGNORE_INDEX)
    return {
        "input_ids": torch.from_numpy(inputs),
        "labels": torch.from_numpy(labels.astype(np.int64)),
    }


def make_sampler(
    shard: TokenShard, block_size: int, seed: int, pack: bool = False
):
    """Build the sampler variant selected by config."""
    if pack:
        return PackedTokenSampler(shard, block_size, seed)
    return TokenWindowSampler(shard, block_size, seed)
