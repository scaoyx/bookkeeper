"""Full-pathway top-k accuracy under the worst-step rank criterion (see docs/evaluation.md)."""

import json
import math
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import click
from tqdm.auto import tqdm

from bookkeeper.utils.cli import report_topk
from bookkeeper.utils.metrics import SmilesMatcher
from bookkeeper.utils.preprocess import parse_step_line

_EXACT = False


def _init(exact: bool) -> None:
    global _EXACT
    _EXACT = exact


def step_dense_rank(path: Path) -> tuple[str, float]:
    data = json.loads(path.read_text())
    match = SmilesMatcher(data["ground_truth"]["final_smiles"] or "", exact=_EXACT)
    preds = sorted(data["unique_predictions"], key=lambda p: (p["count"], p["score"]), reverse=True)
    rank, prev = 0, None
    for p in preds:
        if p["count"] != prev:
            rank += 1
            prev = p["count"]
        if match(p["predicted_smiles"]):
            return data["key"], rank
    return data["key"], math.inf


@click.command()
@click.option(
    "-r",
    "--step-results",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Output directory of step_accuracy.py run on the full test set.",
)
@click.option(
    "--steps-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Raw step file used to build the test LMDB (defines step keys).",
)
@click.option(
    "--pathways-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Reference routes, one per line: s0>>s1>>...>>sN|reaction_id",
)
@click.option("--exclude-ids", default="PM,RS,RC,PC", show_default=True)
@click.option("-k", "--max-k", default=10, show_default=True)
@click.option("--exact", is_flag=True, help="Exact canonical-SMILES match only (no hydrogen-stripped match).")
@click.option("-j", "--workers", default=os.cpu_count() or 1, show_default=True)
def main(step_results, steps_file, pathways_file, exclude_ids, max_k, exact, workers):
    exclude = set(exclude_ids.split(",")) if exclude_ids else set()

    files = sorted(step_results.glob("datapoint_*.json"))
    with Pool(workers, initializer=_init, initargs=(exact,)) as pool:
        step_rank = dict(tqdm(pool.imap_unordered(step_dense_rank, files, chunksize=64), total=len(files)))

    # step key <reaction_id>_<k> as assigned by preprocessing
    edge_key: dict[tuple[str, str], str] = {}
    counter: dict[str, int] = defaultdict(int)
    with open(steps_file) as f:
        for line in f:
            parsed = parse_step_line(line)
            if parsed is None:
                continue
            mech, rxn = parsed
            edge_key[(rxn, mech)] = f"{rxn}_{counter[rxn]}"
            counter[rxn] += 1

    routes: dict[str, list[list[str]]] = defaultdict(list)
    with open(pathways_file) as f:
        for line in f:
            if "|" not in line:
                continue
            s, rxn = line.strip().rsplit("|", 1)
            routes[rxn].append(s.split(">>"))

    stats: dict[str, int] = defaultdict(int)
    path_rank: dict[str, float] = {}
    for rxn, rs in routes.items():
        if rxn in exclude:
            stats["excluded_by_id"] += 1
            continue
        best = None
        for states in rs:
            stats["routes_total"] += 1
            worst, complete = 0.0, True
            for a, b in zip(states[:-1], states[1:]):
                if a == b:
                    continue
                key = edge_key.get((rxn, f"{a}>>{b}"))
                if key is None or key not in step_rank:
                    complete = False
                    break
                worst = max(worst, step_rank[key])
            if not complete:
                stats["routes_dropped_missing"] += 1
                continue
            best = worst if best is None else min(best, worst)
        if best is None:
            stats["reactions_dropped_no_complete_route"] += 1
            continue
        path_rank[rxn] = best

    extra = {
        "num_reactions_in_file": len(routes),
        "num_step_results": len(step_rank),
        **stats,
        "excluded_ids": sorted(exclude),
    }
    print(json.dumps(extra, indent=2))
    correct = {k: sum(r <= k for r in path_rank.values()) for k in range(1, max_k + 1)}
    name = f"path_rank_topk_{'exact' if exact else 'lenient'}.json"
    report_topk(
        step_results / name, "Top-k path accuracy (worst-step rank)", len(path_rank), correct, max_k, exact, **extra
    )


if __name__ == "__main__":
    main()
