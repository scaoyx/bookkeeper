# Examples

The running example is the bromination of (2-aminopyridin-3-yl)methanol with Br₂ in acetic acid, a
reaction from the FlowER test set. Both scripts use the default model; pass `--config` or
`--checkpoint` to choose another (see [Data](data.md#model-checkpoints)). Sampling and ranking are
described in [Concepts](concepts.md#sampling-bookkeepersamplerspy).

## Sample complete pathways

```bash
uv run python scripts/examples/sample_pathways.py --smiles "BrBr.CC(=O)O.Nc1ncccc1CO" --num-pathways 64
```

```
3 unique outcomes from 64 samples (18 invalid or incomplete)

#1  frequency 35/64  (14 arrows)
  products: Br.CC(=O)O.Nc1ncc(Br)cc1CO

#2  frequency 10/64  (8 arrows)
  products: Br.CC(=O)O.Nc1nccc(Br)c1CO
```

The top-ranked outcome is the reported 5-bromo product, and the 4-bromo regioisomer is second.
Sampling is stochastic, so frequencies vary between runs.

## Predict the next elementary step

```bash
uv run python scripts/examples/predict_step.py \
    --smiles "BrBr.CC(=O)O.Nc1ncccc1CO" --num-samples 64 --json-output outputs/step.json
```

The top-ranked step is electrophilic attack of Br₂ at C5, which forms the σ-complex. Its JSON entry
is shown under [Output](#output---json-output).

## Input

- **Atom-mapped SMILES with explicit hydrogens** is the native format, e.g.
  `[Br:1][Br:2].[C:3]([H:16])([H:17])([H:18])...`. Any implicit hydrogens are added with new map
  numbers.
- **Unmapped SMILES** are accepted: hydrogens are made explicit and atoms are numbered 1..N in SMILES
  order.
- **Complete reactant pool.** Include every species that takes part (reagents, catalysts,
  counter-ions, protic solvent molecules) in the right stoichiometry. Arrows only move existing
  electrons, so no atom can appear.

## Output (`--json-output`)

```json
{
  "rank": 1,
  "count": 7,
  "score": 20.11,
  "smiles": "CC(=O)O.NC1=C(CO)[CH+]C(Br)C=N1.[Br-]",
  "mapped_smiles": "[Br-:2].[Br:1][C:11]1([H:23])[C:10]([H:22])=[N:9][C:8]([N:7]([H:20])[H:21])=[C:13]([C:14]([O:15][H:27])([H:25])[H:26])[C+:12]1[H:24].[C:3]([C:4](=[O:5])[O:6][H:19])([H:16])([H:17])[H:18]",
  "arrows": [
    "Electron(8, 9)->Electron(9, 10)",
    "Electron(10, 11)->Electron(1, 11)",
    "Electron(1, 2)->Electron(2)",
    "Electron(8, 9)->Electron(9, 10)",
    "Electron(12, 13)->Electron(8, 13)",
    "Electron(1, 2)->Electron(2)",
    "Electron(12, 13)->Electron(8, 13)",
    "Electron(10, 11)->Electron(1, 11)"
  ]
}
```

- **`count`** is the number of samples that gave this outcome. Samples that end in an invalid state,
  or don't finish within the move budget, are not listed, so the counts can sum to less than the
  number of samples.
- **`score`** is the mean raw logit of the representative sample's moves. It is only used to break
  ties.
- **`arrows`** lists single-electron moves in the notation of [Concepts](concepts.md). A two-electron
  curly arrow is two identical moves, so the eight moves above are four curly arrows:
  - the C10=C11 π bond attacks Br1;
  - the Br1–Br2 bond breaks to give bromide;
  - the N9=C8 π bond shifts to N9=C10;
  - the C12=C13 π bond shifts to C13=C8, leaving the cation on C12.

## Python

```python
from bookkeeper.samplers import Sampler
from bookkeeper.shortcuts import AllInOneLoader, PathwayPredictor, StepPredictor, prepare_input

model = AllInOneLoader("data/trained_models/bookkeeper_xl_train.yml").model().to("cuda")
smiles = "BrBr.CC(=O)O.Nc1ncccc1CO"

steps = StepPredictor(model, num_samples=64).one(smiles)  # list[Candidate]
paths = PathwayPredictor(model, num_pathways=64).one(smiles)

# lower level: work with the electron bag directly
structure, electron_bag = prepare_input(smiles)
results = Sampler(model, temperature=1.0).sample_steps(structure, electron_bag, num_samples=64)
```
