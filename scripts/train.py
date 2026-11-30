"""Train BOOKKEEPER (see docs/training.md)."""

import datetime
import pathlib

import click
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import callbacks, loggers, strategies

from bookkeeper.training.data_module import MechanisticDataModule
from bookkeeper.training.model_wrapper import ModelWrapper


@click.command()
@click.argument("config_path", type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--devices", type=int, default=1, show_default=True, help="Number of GPUs (DDP).")
@click.option("--ckpt-path", type=click.Path(exists=True, dir_okay=False), default=None, help="Resume a run.")
@click.option(
    "--log-dir", type=click.Path(file_okay=False, path_type=pathlib.Path), default="./logs", show_default=True
)
@click.option("--wandb/--no-wandb", "use_wandb", default=True, show_default=True)
@click.option("--wandb-project", default="bookkeeper", show_default=True)
def main(config_path, devices, ckpt_path, log_dir, use_wandb, wandb_project):
    torch.set_float32_matmul_precision("medium")
    config = OmegaConf.load(config_path)
    assert isinstance(config, DictConfig)
    pl.seed_everything(config.training.seed)

    run_name = f"{config_path.stem}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = log_dir / run_name

    datamodule = MechanisticDataModule(
        **config.data,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        featurizer_seed=config.training.seed,
    )
    model = ModelWrapper(config)

    logger = (
        loggers.WandbLogger(project=wandb_project, name=run_name, save_dir=run_dir)
        if use_wandb
        else loggers.CSVLogger(save_dir=run_dir, name="")
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=devices,
        strategy=strategies.DDPStrategy(static_graph=True),
        num_sanity_val_steps=1,
        log_every_n_steps=1,
        callbacks=[
            callbacks.ModelCheckpoint(dirpath=run_dir, save_last=True, monitor="step", mode="max", save_top_k=3),
            callbacks.LearningRateMonitor(logging_interval="step"),
        ],
        logger=logger,
        **config.trainer,
    )
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)


if __name__ == "__main__":
    main()
