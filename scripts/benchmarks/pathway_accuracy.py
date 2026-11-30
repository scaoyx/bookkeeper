"""Top-k final-product accuracy from sampled pathways (see docs/evaluation.md)."""

import json
from collections import defaultdict
from pathlib import Path

import click
from rdkit import Chem
from tqdm.auto import tqdm

from bookkeeper.chem.mech import get_atom_and_electron_bags, parse_smiles
from bookkeeper.chem.to_mol import format_mol_to_smiles, structure_and_electrons_to_mol
from bookkeeper.samplers import Sampler, SampleResult
from bookkeeper.shortcuts import load_model
from bookkeeper.utils.cli import report_topk, run_options, score_options
from bookkeeper.utils.metrics import canon_smiles_equal, strip_hydrogens, topk_hits
from bookkeeper.utils.parallel import parse_devices, run_sharded


def parse_pathway_line(line: str) -> list[str] | None:
    line = line.strip()
    if not line or ">>" not in line:
        return None
    mols = [m.strip() for m in line.split("|")[0].split(">>")]
    return mols if len(mols) >= 2 else None


def save_results(output_dir: Path, idx: int, reactants: str, products: str, structure, pathways: list[SampleResult]):
    groups: dict[str, list[SampleResult]] = {}
    for pathway in pathways:
        smiles = format_mol_to_smiles(structure_and_electrons_to_mol(structure, pathway.electron_bag))
        groups.setdefault(smiles or "INVALID", []).append(pathway)

    products_out = []
    for final_smiles, group in groups.items():
        rep = group[0]
        products_out.append(
            {
                "num_pathways_to_this_product": len(group),
                "avg_score": float(rep.avg_score),
                "matches_ground_truth_product": final_smiles != "INVALID"
                and canon_smiles_equal(final_smiles, products),
                "final_smiles": final_smiles,
                "representative_arrow_sequence": [str(a) for a in rep.arrows],
            }
        )
    products_out.sort(key=lambda x: (-x["num_pathways_to_this_product"], -x["avg_score"]))
    output = {
        "ground_truth": {"reactants_smiles": reactants, "final_products_smiles": products},
        "unique_final_products": products_out,
    }
    with open(output_dir / f"reaction_{idx:06d}.json", "w") as f:
        json.dump(output, f, indent=2)


def evaluate_range(
    start, end, device, config, checkpoint, reactions, output_dir, num_pathways, max_len, temperature, skip
):
    sampler = Sampler(load_model(config, checkpoint).to(device), temperature=temperature, device=device)
    failed: list[int] = []
    for i in tqdm(range(start, end), desc=device):
        if skip and (output_dir / f"reaction_{i:06d}.json").exists():
            continue
        try:
            reactants, products = reactions[i][0], reactions[i][-1]
            structure, electron_bag = get_atom_and_electron_bags(parse_smiles(reactants))
            products_mol = Chem.MolFromSmiles(products)
            for atom in products_mol.GetAtoms():
                atom.SetAtomMapNum(0)
            products_canonical = Chem.MolToSmiles(products_mol, canonical=True)
            pathways = sampler.sample_pathways(structure, electron_bag, num_pathways=num_pathways, max_len=max_len)
            save_results(output_dir, i, reactants, products_canonical, structure, pathways)
        except Exception:
            failed.append(i)
    return failed


@click.group()
def cli():
    pass


@cli.command()
@click.option("-d", "--data-file", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("-n", "--num-pathways", default=64, show_default=True)
@click.option("--max-len", default=100, show_default=True, help="Maximum arrows per trajectory.")
@click.option("--temperature", default=0.7, show_default=True)
@run_options
def run(
    data_file,
    num_pathways,
    max_len,
    temperature,
    config,
    checkpoint,
    device,
    output_dir,
    limit,
    gpu_ids,
    seed,
    skip_existing,
):
    """Sample complete pathways from the reactants of each reference pathway."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        load_model(config)  # download once before spawning workers
    with open(data_file) as f:
        reactions = [p for p in (parse_pathway_line(line) for line in f) if p is not None]
    if limit is not None:
        reactions = reactions[:limit]
    args = (config, checkpoint, reactions, output_dir, num_pathways, max_len, temperature, skip_existing)
    parts = run_sharded(evaluate_range, len(reactions), parse_devices(device, gpu_ids), args, seed)
    failed = sorted(i for part in parts for i in part)
    meta = {
        "data_file": str(data_file),
        "num_reactions": len(reactions),
        "num_pathways": num_pathways,
        "max_len": max_len,
        "temperature": temperature,
        "seed": seed,
        "failed_indices": failed,
    }
    (output_dir / "run_info.json").write_text(json.dumps(meta, indent=2))
    print(f"Done: {len(reactions) - len(failed)} written, {len(failed)} failed.")


@cli.command()
@score_options
def score(results_dir, max_k, exact):
    """Frequency-ranked top-k final-product accuracy."""
    correct: dict[int, int] = defaultdict(int)
    total = 0
    for path in tqdm(sorted(results_dir.glob("reaction_*.json"))):
        data = json.loads(path.read_text())
        products = data["unique_final_products"]
        if not products:
            continue
        stripped_gt = "" if exact else strip_hydrogens(data["ground_truth"]["final_products_smiles"])
        ranked = sorted(products, key=lambda p: (p["num_pathways_to_this_product"], p["avg_score"]), reverse=True)
        matches = [
            p["matches_ground_truth_product"]
            or (bool(stripped_gt) and strip_hydrogens(p["final_smiles"]) == stripped_gt)
            for p in ranked[:max_k]
        ]
        for k, hit in enumerate(topk_hits(matches, max_k), start=1):
            correct[k] += hit
        total += 1
    name = f"product_topk_{'exact' if exact else 'lenient'}.json"
    report_topk(results_dir / name, "Top-k product accuracy", total, correct, max_k, exact)


if __name__ == "__main__":
    cli()
