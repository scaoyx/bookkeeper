"""Lightning training module."""

from typing import cast

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig

from ..models.bookkeeper import BookkeeperModel


class ModelWrapper(pl.LightningModule):
    """Lightning module: AdamW, linear warm-up then constant learning rate, loss = gate + destination."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        cfg = DictConfig(cfg)
        self.save_hyperparameters(cfg)
        self.model = BookkeeperModel(**cfg.model)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.hparams["training"]["lr"])
        warmup_steps = self.hparams["training"]["warmup_steps"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / warmup_steps, 1.0))
        out = {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
        return cast(OptimizerLRSchedulerConfig, out)

    def forward(self, batch: dict[str, torch.Tensor]):
        gate_logits, assign_logits = self.model(
            atomic_number=batch["atomic_number"],
            electron_src=batch["electron_src"],
            electron_dst_i=batch["electron_dst"][..., 0],
        )
        loss_gate, loss_assign = self.model.get_loss(
            gate_logits=gate_logits,
            assign_logits=assign_logits,
            electron_src=batch["electron_src"],
            electron_dst=batch["electron_dst"],
        )
        return {
            "loss": loss_gate + loss_assign,
            "loss_gate": loss_gate,
            "loss_assign": loss_assign,
            "gate_logits": gate_logits,
            "assign_logits": assign_logits,
        }

    def log_outputs(self, outputs: dict[str, torch.Tensor], stage: str) -> None:
        on_step = stage == "train"
        self.log(f"{stage}/loss", outputs["loss"], on_step=on_step, on_epoch=not on_step, prog_bar=True, logger=True)
        for key, value in outputs.items():
            if key.startswith("loss_"):
                self.log(f"{stage}/{key}", value, on_step=on_step, on_epoch=not on_step, logger=True)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        output = self(batch)
        self.log_outputs(output, "train")
        return output["loss"]

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        self.log_outputs(self(batch), "val")
