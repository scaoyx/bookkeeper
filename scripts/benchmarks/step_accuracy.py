"""Top-k elementary-step accuracy (see docs/evaluation.md)."""

import json
from collections import defaultdict
from pathlib import Path

import click
from tqdm.auto import tqdm

from bookkeeper.chem.to_mol import format_mol_to_smiles, structure_and_electrons_to_mol
from bookkeeper.samplers import Sampler, SampleResult
from bookkeeper.shortcuts import load_model
from bookkeeper.utils.cli import report_topk, run_options, score_options
from bookkeeper.utils.lmdb_dataset import MechanisticData, MechanisticDataset
from bookkeeper.utils.metrics import SmilesMatcher, topk_hits
from bookkeeper.utils.parallel import parse_devices, run_sharded


def save_results(output_dir: Path, idx: int, data: MechanisticData, results: list[SampleResult]) -> None:
    eb_truth = data.electron_bag.copy()
    for arrow in data.arrows:
        eb_truth.push(arrow)
    smiles_truth = format_mol_to_smiles(structure_and_electrons_to_mol(data.structure, eb_truth))

    groups: dict[tuple, list[SampleResult]] = {}
    for result in results:
        groups.setdefault(tuple(sorted(result.arrows)), []).append(result)

    predictions = []
    for group in groups.values():
        result = group[0]
        smiles_pred = format_mol_to_smiles(structure_and_electrons_to_mol(data.structure, result.electron_bag))
        predictions.append(
            {
                "count": len(group),
                "score": float(result.avg_score),
                "predicted_smiles": smiles_pred,
                "arrows": [str(a) for a in result.arrows],
            }
        )
    predictions.sort(key=lambda x: (-x["count"], -x["score"]))

    output = {
        "key": f"{data.reaction_id}_{data.step_index}",
        "ground_truth": {"arrows": [str(a) for a in data.arrows], "final_smiles": smiles_truth},
        "unique_predictions": predictions,
    }
    with open(output_dir / f"datapoint_{idx:06d}.json", "w") as f:
        json.dump(output, f, indent=2)


def evaluate_range(start, end, device, config, checkpoint, dataset_path, output_dir, num_samples, temperature, skip):
    dataset = MechanisticDataset(dataset_path)
    sampler = Sampler(load_model(config, checkpoint).to(device), temperature=temperature, device=device)
    skipped: list[int] = []
    for i in tqdm(range(start, end), desc=device):
        if skip and (output_dir / f"datapoint_{i:06d}.json").exists():
            continue
        data = dataset.get_raw_data(i)
        results = sampler.sample_steps(data.structure, data.electron_bag, num_samples=num_samples)
        if not results:
            skipped.append(i)
            continue
        save_results(output_dir, i, data, results)
    return skipped


@click.group()
def cli():
    pass


@cli.command()
@click.option("-d", "--dataset", "dataset_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("-n", "--num-samples", default=64, show_default=True)
@click.option("--temperature", default=1.0, show_default=True)
@run_options
def run(
    dataset_path, num_samples, temperature, config, checkpoint, device, output_dir, limit, gpu_ids, seed, skip_existing
):
    """Sample candidate elementary steps for every step in an LMDB dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        load_model(config)  # download once before spawning workers
    n = len(MechanisticDataset(dataset_path))
    n = n if limit is None else min(limit, n)
    args = (config, checkpoint, dataset_path, output_dir, num_samples, temperature, skip_existing)
    parts = run_sharded(evaluate_range, n, parse_devices(device, gpu_ids), args, seed)
    skipped = sorted(i for part in parts for i in part)
    meta = {
        "dataset": str(dataset_path),
        "num_datapoints": n,
        "num_samples": num_samples,
        "temperature": temperature,
        "seed": seed,
        "no_valid_sample_indices": skipped,
    }
    (output_dir / "run_info.json").write_text(json.dumps(meta, indent=2))
    print(f"Done: {n - len(skipped)} written, {len(skipped)} with no valid sample.")


@cli.command()
@score_options
def score(results_dir, max_k, exact):
    """Frequency-ranked top-k accuracy over the written datapoint files."""
    correct: dict[int, int] = defaultdict(int)
    files = sorted(results_dir.glob("datapoint_*.json"))
    for path in tqdm(files):
        data = json.loads(path.read_text())
        match = SmilesMatcher(data["ground_truth"]["final_smiles"] or "", exact=exact)
        preds = sorted(data["unique_predictions"], key=lambda p: (p["count"], p["score"]), reverse=True)
        for k, hit in enumerate(topk_hits([match(p["predicted_smiles"]) for p in preds[:max_k]], max_k), start=1):
            correct[k] += hit
    name = f"step_topk_{'exact' if exact else 'lenient'}.json"
    report_topk(results_dir / name, "Top-k step accuracy", len(files), correct, max_k, exact)


if __name__ == "__main__":
    cli()
