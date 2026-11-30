# Training

After [building the training and validation sets](data.md#2-build-the-training-and-test-sets):

```bash
uv run python scripts/train.py configs/bookkeeper_xl_train.yml --devices 4
```

`configs/bookkeeper_xl_train.yml` contains all hyperparameters of the released `bookkeeper_xl_train`
model. That model has 27.4M parameters and was trained on 4 GPUs; its checkpoint is from step
318,226.

Checkpoints and logs go to `logs/<config>-<timestamp>/`. Logging uses Weights & Biases by default
(`--no-wandb` switches to CSV). Resume with `--ckpt-path logs/<run>/last.ckpt`.

To turn a training checkpoint into a weights-only release checkpoint:

```bash
uv run python scripts/export_model.py logs/<run>/last.ckpt data/trained_models/my_model.ckpt
```

To use it, pass `--checkpoint data/trained_models/my_model.ckpt` to any script.
