"""Options and reporting shared by the command-line scripts."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import click
import torch

_MODEL_OPTIONS = [
    click.option("-c", "--config", default="data/trained_models/bookkeeper_xl_train.yml", show_default=True),
    click.option("--checkpoint", default=None, help="Local released checkpoint (overrides --config)."),
    click.option(
        "--device",
        default=lambda: "cuda" if torch.cuda.is_available() else "cpu",
        show_default="cuda if available, else cpu",
    ),
]

_RUN_OPTIONS = [
    click.option("-o", "--output-dir", type=click.Path(path_type=Path), required=True),
    click.option("--limit", type=int, default=None, help="Only evaluate the first N inputs."),
    click.option("--gpu-ids", default=None, help="e.g. 0,1,2,3 to shard across GPUs (overrides --device)."),
    click.option("--seed", default=2026, show_default=True),
    click.option("--skip-existing/--no-skip-existing", default=True, show_default=True),
]

_SCORE_OPTIONS = [
    click.option("-r", "--results-dir", type=click.Path(exists=True, path_type=Path), required=True),
    click.option("-k", "--max-k", default=10, show_default=True),
    click.option("--exact", is_flag=True, help="Exact canonical-SMILES match only (no hydrogen-stripped match)."),
]


def _apply(options: list) -> Callable:
    def decorator(f: Callable) -> Callable:
        for option in reversed(options):
            f = option(f)
        return f

    return decorator


model_options = _apply(_MODEL_OPTIONS)
run_options = _apply(_MODEL_OPTIONS + _RUN_OPTIONS)
score_options = _apply(_SCORE_OPTIONS)


def report_topk(
    out_path: Path, title: str, total: int, correct: Mapping[int, int], max_k: int, exact: bool, **extra: Any
) -> None:
    """Print top-k accuracies and write them, with ``extra`` fields, to ``out_path`` (JSON)."""
    acc = {k: correct.get(k, 0) / total if total else 0.0 for k in range(1, max_k + 1)}
    print(f"{title} (n={total}, {'exact' if exact else 'lenient'} matching)")
    for k, a in acc.items():
        print(f"  top-{k:<3d} {a:.4f}")
    out_path.write_text(json.dumps({"n": total, "exact": exact, **extra, "topk_accuracy": acc}, indent=2))
