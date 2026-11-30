"""Convert a Lightning training checkpoint into a weights-only release checkpoint (see docs/training.md)."""

import pathlib

import click
import torch
from omegaconf import OmegaConf

import bookkeeper
from bookkeeper.models.bookkeeper import BookkeeperModel
from bookkeeper.utils.download import sha256sum


@click.command()
@click.argument("lightning_ckpt", type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path))
@click.argument("output", type=click.Path(dir_okay=False, path_type=pathlib.Path))
def main(lightning_ckpt, output):
    ckpt = torch.load(lightning_ckpt, map_location="cpu", weights_only=False)
    hparams = ckpt["hyper_parameters"]
    model_cfg = OmegaConf.to_container(OmegaConf.create(dict(hparams["model"])), resolve=True)
    assert isinstance(model_cfg, dict)
    state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}

    model = BookkeeperModel(**model_cfg)  # type: ignore[arg-type]
    model.load_state_dict(state_dict)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_cfg": model_cfg, "state_dict": model.state_dict(), "bookkeeper_version": bookkeeper.__version__},
        output,
    )
    print(f"model_cfg: {model_cfg}")
    print(f"trainable parameters: {n_params:,} (global_step {ckpt.get('global_step')}, epoch {ckpt.get('epoch')})")
    print(f"saved {output} ({output.stat().st_size / 2**20:.1f} MiB)")
    print(f"sha256: {sha256sum(output)}")


if __name__ == "__main__":
    main()
