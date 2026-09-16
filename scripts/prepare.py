"""Offline dataset preparation: clean, split, tokenize, write immutable shards.

Run this once per dataset version; training never downloads or preprocesses.
A new filter pass creates a new directory (``data/v1``) instead of mutating v0.

Usage:
    # TinyStories-style corpus (stories separated by <|endoftext|>)
    python scripts/prepare.py --out-dir data/v1 --vocab-size 8192 \
        --input data/raw/train.txt --valid-input data/raw/valid.txt \
        --max-chars 150000000 --tokenizer-sample-mb 40

    # Synthetic corpus, for pipeline smoke tests
    python scripts/prepare.py --out-dir data/smoke --vocab-size 300
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pixel import runtime  # noqa: E402
from pixel.data import ByteBPETokenizer, TokenShard  # noqa: E402

MIN_DOC_TOKENS = 2
ENDOFTEXT = "<|endoftext|>"
_WHITESPACE = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


# -- cleaning --------------------------------------------------------------


def clean_document(text: str) -> str | None:
    """Normalize whitespace and drop documents that carry no signal."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text).strip()
    if len(text) < 8:
        return None
    if not any(ch.isalnum() for ch in text):
        return None
    return text


def deduplicate(documents: list[str]) -> tuple[list[str], int]:
    seen: set[str] = set()
    kept: list[str] = []
    for doc in documents:
        key = runtime.sha256_text(doc)
        if key in seen:
            continue
        seen.add(key)
        kept.append(doc)
    return kept, len(documents) - len(kept)


def split_documents_from_text(text: str, mode: str = "auto") -> list[str]:
    """Split a corpus file into documents.

    ``endoftext`` handles TinyStories and similar packed corpora. A truncated
    final document (as produced by a byte-range download) is dropped rather
    than trained on as a partial story.
    """
    if mode == "auto":
        mode = "endoftext" if ENDOFTEXT in text else "blank-line"
    if mode == "endoftext":
        parts = text.split(ENDOFTEXT)
        if not text.rstrip().endswith(ENDOFTEXT):
            parts = parts[:-1]  # incomplete tail from a partial download
        return [part for part in parts if part.strip()]
    return [part for part in re.split(r"\n\s*\n", text) if part.strip()]


def _load_documents(
    path: Path, split_on: str, max_chars: int | None = None
) -> tuple[list[str], int]:
    text = path.read_text(encoding="utf-8")
    if max_chars is not None and max_chars < len(text):
        text = text[:max_chars]
    raw = split_documents_from_text(text, split_on)
    cleaned = [doc for doc in (clean_document(d) for d in raw) if doc is not None]
    return deduplicate(cleaned)


# -- synthetic corpus ------------------------------------------------------


def _arithmetic(rng: random.Random) -> str:
    a, b = rng.randint(1, 40), rng.randint(1, 40)
    op = rng.choice(["+", "-", "*"])
    value = {"+": a + b, "-": a - b, "*": a * b}[op]
    steps = []
    if op == "*":
        steps.append(f"{a} * {b} means {b} added {a} times.")
    elif op == "-":
        steps.append(f"Start at {a} and count down {b}.")
    else:
        steps.append(f"Start at {a} and count up {b}.")
    return f"Question: What is {a} {op} {b}?\n{steps[0]}\nAnswer: {value}."


def _transitivity(rng: random.Random) -> str:
    names = rng.sample(["A", "B", "C", "D", "E"], 3)
    facts = [f"{names[0]} > {names[1]}.", f"{names[1]} > {names[2]}."]
    rng.shuffle(facts)
    return (
        "Given:\n"
        + "\n".join(facts)
        + f"\nQuestion: Is {names[0]} > {names[2]}?\n"
        + f"Answer: yes, because {names[0]} > {names[1]} and {names[1]} > {names[2]}."
    )


def _sequence(rng: random.Random) -> str:
    start = rng.randint(1, 9)
    step = rng.randint(2, 6)
    terms = [start + step * i for i in range(5)]
    nxt = start + step * 5
    return (
        f"Sequence: {', '.join(str(t) for t in terms)}.\n"
        f"Each term increases by {step}.\nAnswer: the next term is {nxt}."
    )


def _sentence(rng: random.Random) -> str:
    subject = rng.choice(["The cat", "A student", "The engineer", "My friend", "The robot"])
    verb = rng.choice(["reads", "builds", "checks", "describes", "repairs"])
    obj = rng.choice(["a small book.", "the old bridge.", "a short plan.", "the quiet garden."])
    return f"{subject} {verb} {obj}"


def generate_synthetic_corpus(n_docs: int, seed: int) -> list[str]:
    """Procedurally generated corpus, a stand-in so the pipeline runs offline."""
    rng = random.Random(seed)
    generators = (_arithmetic, _transitivity, _sequence, _sentence)
    return [rng.choice(generators)(rng) for _ in range(n_docs)]


# -- splits ----------------------------------------------------------------


def split_documents(
    documents: list[str], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[str]]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {ratios}")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    n_train = int(len(order) * ratios[0])
    n_valid = int(len(order) * ratios[1])
    groups = {
        "train": order[:n_train],
        "valid": order[n_train : n_train + n_valid],
        "test": order[n_train + n_valid :],
    }
    return {name: [documents[i] for i in idx] for name, idx in groups.items()}


# -- main ------------------------------------------------------------------


def build_dataset(
    out_dir: Path,
    *,
    vocab_size: int,
    seed: int,
    input_path: Path | None,
    docs_per_split: int,
    ratios: tuple[float, float, float],
    valid_input: Path | None = None,
    test_input: Path | None = None,
    split_on: str = "auto",
    max_chars: int | None = None,
    tokenizer_sample_mb: float = 40.0,
) -> dict:
    """Build an immutable dataset version.

    Prefer passing the corpus's own validation file: splitting a training file
    is a fallback, and using the official held-out split avoids leakage.
    """
    if input_path is not None:
        train_docs, removed = _load_documents(input_path, split_on, max_chars)
        if valid_input is not None:
            valid_docs, _ = _load_documents(valid_input, split_on)
            if test_input is not None:
                test_docs, _ = _load_documents(test_input, split_on)
            else:
                half = max(1, len(valid_docs) // 2)
                valid_docs, test_docs = valid_docs[:half], valid_docs[half:]
        else:
            groups = split_documents(train_docs, ratios, seed)
            train_docs, valid_docs, test_docs = (
                groups["train"],
                groups["valid"],
                groups["test"],
            )
        splits = {"train": train_docs, "valid": valid_docs, "test": test_docs}
        source = {
            "kind": "file",
            "train": str(input_path),
            "valid": str(valid_input) if valid_input else None,
            "test": str(test_input) if test_input else None,
            "split_on": split_on,
            "max_chars": max_chars,
        }
    else:
        splits = {
            "train": generate_synthetic_corpus(docs_per_split, seed),
            "valid": generate_synthetic_corpus(max(8, docs_per_split // 6), seed + 1),
            "test": generate_synthetic_corpus(max(8, docs_per_split // 6), seed + 2),
        }
        removed = 0
        source = {"kind": "synthetic", "generator": "scripts/prepare.py"}

    if not splits["train"]:
        raise ValueError(f"no training documents loaded from {input_path}")

    # Fit the tokenizer on a bounded sample so cost stays predictable.
    sample_budget = int(tokenizer_sample_mb * 1_000_000)
    sample: list[str] = []
    used = 0
    for doc in splits["train"]:
        if used >= sample_budget:
            break
        sample.append(doc)
        used += len(doc) + 1
    tokenizer = ByteBPETokenizer()
    tokenizer.train("\n".join(sample), vocab_size=vocab_size)
    if tokenizer.vocab_size < vocab_size:
        print(
            f"note: tokenizer stopped at vocab {tokenizer.vocab_size} "
            f"(requested {vocab_size}); merges exhausted",
            file=sys.stderr,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_dir / "tokenizer.json")

    split_report: dict[str, dict] = {}
    for name, documents in splits.items():
        encoded = [tokenizer.encode(doc, add_eos=True) for doc in documents]
        encoded = [ids for ids in encoded if len(ids) >= MIN_DOC_TOKENS]
        if not encoded:
            raise ValueError(f"split '{name}' is empty after tokenization")
        shard = TokenShard.from_documents(encoded)
        shard.save(out_dir / name)
        tokens_path = out_dir / f"{name}.tokens.npy"
        offsets_path = out_dir / f"{name}.offsets.npy"
        lengths = sorted(len(ids) for ids in encoded)
        split_report[name] = {
            "documents": shard.n_docs,
            "tokens": shard.n_tokens,
            "doc_tokens_min": lengths[0],
            "doc_tokens_median": lengths[len(lengths) // 2],
            "doc_tokens_max": lengths[-1],
            "tokens_sha256": runtime.sha256_file(tokens_path),
            "offsets_sha256": runtime.sha256_file(offsets_path),
        }

    manifest = {
        "version": out_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "source": source,
        "cleaning": {
            "min_doc_chars": 8,
            "min_doc_tokens": MIN_DOC_TOKENS,
            "deduplicated_documents": removed,
            "tokenizer_sample_mb": tokenizer_sample_mb,
        },
        "tokenizer": {
            "type": "byte_bpe",
            "vocab_size": tokenizer.vocab_size,
            "sha256": runtime.sha256_file(out_dir / "tokenizer.json"),
        },
        "splits": split_report,
    }
    runtime.write_json(out_dir / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/v0"))
    parser.add_argument("--input", type=Path, default=None, help="training corpus")
    parser.add_argument("--valid-input", type=Path, default=None, help="held-out corpus")
    parser.add_argument("--test-input", type=Path, default=None)
    parser.add_argument(
        "--split-on", choices=("auto", "endoftext", "blank-line"), default="auto"
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="truncate the training corpus to this many characters",
    )
    parser.add_argument("--tokenizer-sample-mb", type=float, default=40.0)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--docs-per-split", type=int, default=400)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VALID", "TEST"),
    )
    args = parser.parse_args(argv)

    manifest = build_dataset(
        args.out_dir,
        vocab_size=args.vocab_size,
        seed=args.seed,
        input_path=args.input,
        docs_per_split=args.docs_per_split,
        ratios=tuple(args.ratios),
        valid_input=args.valid_input,
        test_input=args.test_input,
        split_on=args.split_on,
        max_chars=args.max_chars,
        tokenizer_sample_mb=args.tokenizer_sample_mb,
    )
    print(json.dumps(manifest["splits"], indent=2))
    print(f"tokenizer vocab: {manifest['tokenizer']['vocab_size']}")
    print(f"wrote dataset -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
