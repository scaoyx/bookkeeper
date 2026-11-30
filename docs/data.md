# Data

## Model checkpoints

| Model config | Trained on | Use for |
|---|---|---|
| `data/trained_models/bookkeeper_xl_train.yml` (default) | FlowER training split | benchmarking on the FlowER test set |
| `data/trained_models/bookkeeper_xl_alldata.yml` | `bookkeeper_xl_train`, then further trained on the validation and test splits | predictions on new chemistry; **not** for test-set evaluation |

When a script loads one of these configs, the checkpoint is downloaded on first use to the YAML's
`checkpoint_path`, and its SHA-256 is checked. To download manually, put the file from the
[Hugging Face repository](https://huggingface.co/datasets/scaoyx/bookkeeper-data) at that path.

## Mechanistic dataset

BOOKKEEPER is trained and evaluated on the mechanistic dataset of Joung et al. in the FlowER release.
This repository does not redistribute that data or any file derived from it. You download it from
FlowER and build every training and benchmark file locally.

### 1. Download

Download `data.zip` from **version 3** of the FlowER figshare record (MIT license):
<https://figshare.com/articles/dataset/FlowER_-_Mechanistic_datasets_and_model_checkpoint/28359407/3>

Unzip it at the repository root. BOOKKEEPER uses `data/flower_new_dataset/{train,val,test}.txt`:
1,933,750 training, 21,723 validation and 218,997 test steps.

> [!WARNING]
> Earlier versions of the record contain only FlowER's original `flower_dataset/` splits, which
> BOOKKEEPER does not use.

### 2. Build the training and test sets

```bash
uv run python scripts/preprocess.py --split train --split val --split test
```

This writes `data/processed/{train,val,test}.lmdb` with their `.keys` files from
`data/flower_new_dataset/`. The training split takes about 13 GB, and parsing runs on all cores
(use `-n` to limit it). A few steps that cannot be converted to arrows are skipped with a message:
116 in the training split.

### 3. Build the benchmark files

```bash
uv run python scripts/make_benchmarks.py
```

`make_benchmarks.py` reads `data/flower_new_dataset/test.txt` and the reaction IDs and route choices
in `data/benchmarks/manifest.json`, which ships with this repository. It writes these files to
`data/benchmarks/`:

| File | Content |
|---|---|
| `test_pathways.txt` | every reference route of every test reaction (66,261 routes, 28,971 reactions) |
| `balanced_pathways.txt` | reaction-size-balanced subset: one reference route for each of 192 test reactions, sampled to give more weight to larger reactions |
| `balanced_steps.txt` | the 1,010 elementary steps along those routes |

The routes of a reaction are all paths through its step graph, from a start state (no incoming step)
to a terminal state: one with a `product>>product` step, or one with no outgoing step. The output
matches the files used for the paper exactly.

## File formats

**Step files.** One elementary step per line:

```
<state_t>>><state_t+1>|<reaction_id>
```

- Both states are atom-mapped SMILES of the whole reacting system (reactants, reagents and solvent)
  with explicit hydrogens. The atom set must be identical on both sides.
- Steps of the same reaction appear in order. The k-th line with a given reaction ID becomes the LMDB
  key `<reaction_id>_<k>`.
- A `product>>product` line marks termination, which is how the model learns to stop.
- If a line has more than two `|`-separated fields, only the first and the last are used.

**Pathway files.** One reference route per line:

```
<s_0>>><s_1>>>...>><s_N>|<reaction_id>
```

**LMDB.** Each value is a pickled `bookkeeper.utils.lmdb_dataset.MechanisticData` (atom structure,
initial electron bag and ground-truth arrows). The key order is stored in the sibling `.keys` file.
