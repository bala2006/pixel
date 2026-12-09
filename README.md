# Pixel

Compact language-model research for Android and local intelligence. `master` is the only canonical integration branch. Pixel 1 is a legacy TinyStories prototype; Pixel 2 Flash and Pro are nested modes of one research checkpoint, not released production models.

## Start here

- [Current verified state](STATUS.md)
- [Repository architecture and migration decisions](docs/architecture/repository.md)
- [Mandatory research rules](RULES.md) · [Contributing](CONTRIBUTING.md)
- [Pixel 2 research index](research/pixel2/README.md) · [Paper readiness scope](docs/pixel2/research-paper-readiness.md)
- [Historical source indexes](experiments/pixel2/README.md) · [Legacy Pixel 1](docs/legacy/pixel1-README.md)

## Layout

```
src/pixel/                 legacy Pixel 1
src/pixel2/                Pixel 2 compatible core and shared modules
configs/pixel2/            effective configurations
experiments/pixel2/        categorized experiment indexes and exact snapshots
research/pixel2/           current evidence index, new attempts and paper
docs/pixel2/               historical evidence and scientific definitions
scripts/                   reproducibility and analysis entrypoints
tests/                     automated regression tests
```

Install CPU development dependencies with `pip install -e ".[dev]"`. For Kaggle, see [environment instructions](docs/guides/environment.md). Historical snapshots can intentionally contain failures. Use the pinned revision and original paths to reproduce them; new training is gated. No Kaggle run is authorized by this reorganization.
