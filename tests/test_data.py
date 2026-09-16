"""Data invariants: tokenizer round-trip, label shifts, masking, resumption."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixel.config import IGNORE_INDEX
from pixel.data import (
    PAD_ID,
    ByteBPETokenizer,
    PackedTokenSampler,
    TokenShard,
    TokenWindowSampler,
    collate_packed,
    collate_windows,
    load_manifest,
    load_shard,
    make_sampler,
    pack_documents,
)

CORPUS = (
    "The cat reads a small book.\n"
    "Question: What is 3 + 4?\nAnswer: 7.\n"
    "Given:\nA > B.\nB > C.\nQuestion: Is A > C?\nAnswer: yes.\n"
    "abababab abababab abababab abababab\n"
) * 8


def _trained_tokenizer(vocab_size: int = 300) -> ByteBPETokenizer:
    tokenizer = ByteBPETokenizer()
    tokenizer.train(CORPUS, vocab_size=vocab_size)
    return tokenizer


def test_tokenizer_round_trips_exactly():
    tokenizer = _trained_tokenizer()
    for text in ["hello world", "A > B.\nB > C.", "  spaced   out  ", "unicode: \u00e9\u00e0\u00fc"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_tokenizer_learns_merges_and_shortens_repetitive_text():
    tokenizer = _trained_tokenizer()
    assert len(tokenizer.merges) > 0
    assert len(tokenizer.encode("abababab")) < 8


def test_tokenizer_save_load_is_lossless(tmp_path: Path):
    tokenizer = _trained_tokenizer()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    assert restored.merges == tokenizer.merges
    assert restored.vocab_size == tokenizer.vocab_size
    assert restored.encode("The cat reads") == tokenizer.encode("The cat reads")


def test_shard_round_trips_through_disk(tmp_path: Path):
    shard = TokenShard.from_documents([[1, 2, 3], [4, 5]])
    prefix = tmp_path / "train"
    shard.save(prefix)
    restored = TokenShard.load(prefix)
    assert restored.n_docs == 2
    assert restored.n_tokens == 5
    assert restored.doc(1).tolist() == [4, 5]
    assert restored.doc_lengths().tolist() == [3, 2]


def test_shard_rejects_inconsistent_offsets():
    with pytest.raises(ValueError, match="offsets\\[-1\\]"):
        TokenShard(tokens=np.arange(5, dtype=np.uint16), offsets=np.array([0, 3, 4]))


def test_collate_shifts_labels_and_ignores_padding():
    batch = collate_windows([np.array([1, 2, 3, 4, 5]), np.array([7, 8])], pad_id=PAD_ID)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4], [7, PAD_ID, PAD_ID, PAD_ID]]
    assert batch["labels"].tolist() == [[2, 3, 4, 5], [8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]


def test_collate_rejects_single_token_windows():
    with pytest.raises(ValueError, match="at least 2 tokens"):
        collate_windows([np.array([1])], pad_id=PAD_ID)


def _is_contiguous_sublist(sub: list[int], full: list[int]) -> bool:
    size = len(sub)
    return any(full[i : i + size] == sub for i in range(len(full) - size + 1))


def test_windows_never_cross_document_boundaries():
    documents = [[1, 2, 3], list(range(10, 18))]
    shard = TokenShard.from_documents(documents)
    sampler = TokenWindowSampler(shard, block_size=4, seed=0)

    for _ in range(40):
        batch = sampler.next_batch(batch_size=8, pad_id=PAD_ID)
        for row in batch["input_ids"].tolist():
            real = [token for token in row if token != PAD_ID]
            assert real, "a window must contain at least one real token"
            matches = [doc for doc in documents if _is_contiguous_sublist(real, doc)]
            assert len(matches) == 1, f"window {real} spans documents or matches none"

            # padding is strictly trailing
            first_pad = next((i for i, t in enumerate(row) if t == PAD_ID), len(row))
            assert all(t == PAD_ID for t in row[first_pad:])


def test_sampler_state_is_restorable():
    shard = TokenShard.from_documents([[1, 2, 3, 4, 5, 6, 7, 8]] * 4)
    first = TokenWindowSampler(shard, block_size=4, seed=7)
    for _ in range(3):
        first.next_batch(batch_size=2, pad_id=PAD_ID)

    snapshot = first.state_dict()
    expected = [first.next_batch(2, PAD_ID)["input_ids"].tolist() for _ in range(3)]

    restored = TokenWindowSampler(shard, block_size=4, seed=999)
    restored.load_state_dict(snapshot)
    actual = [restored.next_batch(2, PAD_ID)["input_ids"].tolist() for _ in range(3)]

    assert actual == expected


def test_sampler_rejects_shards_without_usable_documents():
    shard = TokenShard.from_documents([[1], [2]])
    with pytest.raises(ValueError, match="at least 2 tokens"):
        TokenWindowSampler(shard, block_size=4, seed=0)


def test_missing_dataset_reports_actionable_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="prepare.py"):
        load_shard(tmp_path, "train")
    with pytest.raises(FileNotFoundError, match="prepare.py"):
        load_manifest(tmp_path)


# -- sequence packing ------------------------------------------------------


def test_packed_blocks_mask_the_document_boundary():
    """Only the single boundary label is dropped, not the whole transition."""
    shard = TokenShard.from_documents([[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    tokens, doc_ids = pack_documents(shard, block_size=4)  # width 5
    assert tokens.tolist() == [[1, 2, 3, 4, 5]]
    assert doc_ids.tolist() == [[0, 0, 0, 1, 1]]

    batch = collate_packed(tokens, doc_ids)
    assert batch["input_ids"][0].tolist() == [1, 2, 3, 4]
    # position 2 -> 3 crosses doc 0 -> doc 1, so that one label is masked
    assert batch["labels"][0].tolist() == [2, 3, IGNORE_INDEX, 5]


def test_packed_batches_are_dense_where_unpacked_pads():
    shard = TokenShard.from_documents([[1, 2, 3], list(range(4, 13))])
    packed = PackedTokenSampler(shard, block_size=8, seed=0)
    unpacked = TokenWindowSampler(shard, block_size=8, seed=0)

    dense = packed.next_batch(4, pad_id=PAD_ID)
    padded = unpacked.next_batch(4, pad_id=PAD_ID)

    # Packed blocks are always full width: no padding is ever emitted.
    assert dense["input_ids"].shape == (4, 8)
    assert not (dense["input_ids"] == PAD_ID).any()

    # The unpacked path must pad, because document 0 is shorter than a window.
    assert (padded["input_ids"] == PAD_ID).any()


def test_packing_raises_token_utilization():
    """The whole point of packing: stop spending compute on padding."""
    documents = [list(range(1, 3 + (index % 19))) for index in range(200)]
    shard = TokenShard.from_documents(documents)
    packed = PackedTokenSampler(shard, block_size=16, seed=0)
    unpacked = TokenWindowSampler(shard, block_size=16, seed=0)

    def utilization(sampler, batches=20):
        usable = capacity = 0
        for _ in range(batches):
            batch = sampler.next_batch(16, pad_id=PAD_ID)
            usable += int((batch["labels"] != IGNORE_INDEX).sum())
            capacity += batch["labels"].numel()
        return usable / capacity

    packed_utilization = utilization(packed)
    unpacked_utilization = utilization(unpacked)
    assert packed_utilization > 0.88, packed_utilization
    assert unpacked_utilization < 0.75, unpacked_utilization
    assert packed_utilization > unpacked_utilization * 1.2


def test_packed_labels_never_cross_documents():
    documents = [list(range(1, 7)), list(range(20, 28)), list(range(50, 56))]
    shard = TokenShard.from_documents(documents)
    sampler = PackedTokenSampler(shard, block_size=4, seed=0)
    width = sampler.block_size

    for _ in range(20):
        rows = sampler.draw(4)
        blocks = sampler.tokens[rows]
        doc_ids = sampler.doc_ids[rows]
        batch = collate_packed(blocks, doc_ids)
        labels = batch["labels"].numpy()
        inputs = batch["input_ids"].numpy()

        for row in range(len(rows)):
            for position in range(width):
                label = int(labels[row][position])
                # inputs are the block minus its last token, so a label at the
                # final position points one past the visible input.
                assert int(inputs[row][position]) == int(blocks[row][position])
                if label == IGNORE_INDEX:
                    continue
                assert label == int(blocks[row][position + 1])
                assert int(doc_ids[row][position]) == int(doc_ids[row][position + 1])
                # and the pair really is consecutive inside one document
                assert label in documents[int(doc_ids[row][position])]


def test_packed_sampler_state_is_restorable():
    shard = TokenShard.from_documents([list(range(1, 40))] * 5)
    first = PackedTokenSampler(shard, block_size=8, seed=3)
    for _ in range(3):
        first.next_batch(batch_size=2, pad_id=PAD_ID)
    snapshot = first.state_dict()
    expected = [first.next_batch(2, PAD_ID)["input_ids"].tolist() for _ in range(3)]

    restored = PackedTokenSampler(shard, block_size=8, seed=999)
    restored.load_state_dict(snapshot)
    actual = [restored.next_batch(2, PAD_ID)["input_ids"].tolist() for _ in range(3)]
    assert actual == expected


def test_make_sampler_selects_the_configured_variant():
    shard = TokenShard.from_documents([list(range(1, 30))] * 3)
    assert isinstance(make_sampler(shard, 8, 0, pack=True), PackedTokenSampler)
    assert isinstance(make_sampler(shard, 8, 0, pack=False), TokenWindowSampler)


def test_packing_rejects_corpus_too_short_for_one_block():
    shard = TokenShard.from_documents([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="long enough"):
        pack_documents(shard, block_size=32)
