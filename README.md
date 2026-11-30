# BOOKKEEPER

[![arXiv](https://img.shields.io/badge/arXiv-2611.17548-b31b1b.svg)](https://arxiv.org/abs/2611.17548)
[![Model weights](https://img.shields.io/badge/%F0%9F%A4%97-model%20weights-yellow)](https://huggingface.co/datasets/scaoyx/bookkeeper-data)

**Electron Bookkeeping Transformer** simulates chemical reactions at mechanistic resolution. It
generates arrow-pushing electron movements, which yields candidate elementary steps and complete
reaction pathways, each written out as explicit electron moves.

## Installation

```bash
git clone https://github.com/scaoyx/bookkeeper.git
cd bookkeeper
uv sync                       # or, in a Python >= 3.11 environment: pip install -e .
```

- **GPU.** A CUDA GPU is recommended for inference and required for training. Inference falls back
  to the CPU when no GPU is available; pass `--device` to choose explicitly.
- **PyTorch.** If the default `torch` wheel doesn't match your CUDA driver, install the matching one
  from <https://pytorch.org> first.
- **Working directory.** Run all commands from the repository root, because paths such as `data/`
  and `outputs/` are relative to it.

## Quick example

```bash
uv run python scripts/examples/sample_pathways.py --smiles "BrBr.CC(=O)O.Nc1ncccc1CO"
```

## Documentation

- [Examples](docs/examples.md): step prediction, pathway sampling, inputs, output format, Python API
- [Data](docs/data.md): model checkpoints, and building the datasets from FlowER's release
- [Training](docs/training.md)
- [Evaluation](docs/evaluation.md): reproducing the benchmarks, with known limitations
- [Concepts](docs/concepts.md): how the electron-bookkeeping formulation maps onto the code

## Citation

```bibtex
@inproceedings{cao2026bookkeeper,
  title     = {Mechanism-Level Chemical Reaction Simulation with Electron Bookkeeping Transformer},
  author    = {Cao, Sarah and Luo, Shitong and Coley, Connor W.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2611.17548},
  archivePrefix = {arXiv},
}
```

Released under the MIT license. The mechanistic dataset is from Joung et al. (FlowER); please cite it
as well if you use it.
