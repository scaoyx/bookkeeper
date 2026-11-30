"""Sample complete arrow-pushing pathways from reactants to products (see docs/examples.md)."""

import json

import click

from bookkeeper.shortcuts import PathwayPredictor, candidates_to_json, load_model
from bookkeeper.utils.cli import model_options


@click.command()
@click.option("-s", "--smiles", required=True, help="Reactant pool, '.'-separated.")
@model_options
@click.option("-n", "--num-pathways", default=64, show_default=True)
@click.option("--temperature", default=0.7, show_default=True)
@click.option("--max-arrows", default=100, show_default=True)
@click.option("--top", default=5, show_default=True)
@click.option("--json-output", type=click.Path(dir_okay=False), default=None)
def main(smiles, config, checkpoint, num_pathways, temperature, max_arrows, top, device, json_output):
    model = load_model(config, checkpoint).to(device)
    predictor = PathwayPredictor(model, num_pathways=num_pathways, temperature=temperature, max_arrows=max_arrows)
    candidates = predictor.one(smiles)

    n_valid = sum(c.count for c in candidates)
    print(
        f"{len(candidates)} unique outcomes from {num_pathways} samples ({num_pathways - n_valid} invalid or incomplete)"
    )
    for rank, c in enumerate(candidates[:top], start=1):
        print(f"\n#{rank}  frequency {c.count}/{num_pathways}  ({len(c.arrows)} arrows)")
        print(f"  products: {c.smiles}")

    if json_output:
        with open(json_output, "w") as f:
            json.dump(candidates_to_json(candidates), f, indent=2)


if __name__ == "__main__":
    main()
