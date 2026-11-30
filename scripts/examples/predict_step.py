"""Predict the next elementary step for a reactant pool (see docs/examples.md)."""

import json

import click

from bookkeeper.shortcuts import StepPredictor, candidates_to_json, load_model
from bookkeeper.utils.cli import model_options


@click.command()
@click.option("-s", "--smiles", required=True, help="Reactant pool, '.'-separated.")
@model_options
@click.option("-n", "--num-samples", default=64, show_default=True)
@click.option("--temperature", default=1.0, show_default=True)
@click.option("--top", default=5, show_default=True, help="Number of candidates to print.")
@click.option("--json-output", type=click.Path(dir_okay=False), default=None, help="Write all candidates as JSON.")
def main(smiles, config, checkpoint, num_samples, temperature, top, device, json_output):
    model = load_model(config, checkpoint).to(device)
    candidates = StepPredictor(model, num_samples=num_samples, temperature=temperature).one(smiles)

    n_valid = sum(c.count for c in candidates)
    print(
        f"{len(candidates)} unique outcomes from {num_samples} samples ({num_samples - n_valid} invalid or incomplete)"
    )
    for rank, c in enumerate(candidates[:top], start=1):
        print(f"\n#{rank}  frequency {c.count}/{num_samples}")
        print(f"  product: {c.smiles}")
        print(f"  arrows : {', '.join(f'{a.src}->{a.dst}' for a in c.arrows) or '(none: stop)'}")

    if json_output:
        with open(json_output, "w") as f:
            json.dump(candidates_to_json(candidates), f, indent=2)


if __name__ == "__main__":
    main()
