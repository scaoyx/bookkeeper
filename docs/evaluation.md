# Evaluation

All benchmarks use the `bookkeeper_xl_train` model with 64 samples per input, ranked as described in
[Concepts](concepts.md#sampling-bookkeepersamplerspy). Each benchmark has a `run` step for sampling
(`--gpu-ids 0,1,2,3` shards it across GPUs) and a `score` step.

## Elementary-step accuracy

Given a state `S_t`, does the predicted `S_{t+1}` match the reference next state?

```bash
# reaction-size-balanced subset (paper Table 8, T = 1.0)
uv run python scripts/preprocess.py -i data/benchmarks/balanced_steps.txt
uv run python scripts/benchmarks/step_accuracy.py run -d data/processed/balanced_steps.lmdb -o outputs/step_balanced
uv run python scripts/benchmarks/step_accuracy.py score -r outputs/step_balanced

# full test set (paper Table 2), about 219k steps
uv run python scripts/benchmarks/step_accuracy.py run -d data/processed/test.lmdb -o outputs/step_test --gpu-ids 0,1,2,3
uv run python scripts/benchmarks/step_accuracy.py score -r outputs/step_test
```

## Product accuracy from sampled pathways

From the reactants of each reference pathway, sample 64 complete trajectories and check whether the
reference final products are among the top-k final states (paper Table 1 "Product accuracy" and
Table 9, T = 0.7).

```bash
uv run python scripts/benchmarks/pathway_accuracy.py run -d data/benchmarks/balanced_pathways.txt -o outputs/path_balanced
uv run python scripts/benchmarks/pathway_accuracy.py score -r outputs/path_balanced
```

## Full-pathway accuracy (worst-step rank)

Following FlowER: a route's rank is the worst ground-truth rank over its elementary steps, and a
reaction's rank is that of its best reference route. This reuses the full-test-set step results.

```bash
uv run python scripts/benchmarks/path_rank.py -r outputs/step_test \
    --steps-file data/flower_new_dataset/test.txt --pathways-file data/benchmarks/test_pathways.txt
```

## Expected results

From the released checkpoint with the commands above:

| Benchmark | n scored | top-1 | top-2 | top-5 | top-10 |
|---|---|---|---|---|---|
| Step, balanced subset | 916 / 1,010 | 88.6 | 92.6 | 94.2 | 94.3 |
| Product, balanced subset | 192 / 192 | 59.9 | 79.7 | 89.1 | 90.1 |
| Step, full test set | 196,651 / 218,979 | 90.7 | 94.1 | 95.1 | 95.4 |
| Path rank, full test set | 23,583 / 28,971 | 85.5 | 90.4 | 93.1 | 93.3 |

Sampling is stochastic, so a different `--seed` or GPU count gives slightly different numbers.

## Evaluation details and known limitations

These choices were used for the reported results and are kept as they are so the results reproduce.
Read them before comparing against other methods.

- **Matching criterion.** By default a prediction counts as correct if its canonical SMILES equals the
  reference, **or** if the two are equal after removing all hydrogens and zeroing all formal charges
  (`bookkeeper.utils.metrics.strip_hydrogens`). The second rule can treat states that differ only by
  a proton transfer as equal (e.g. `O=C=[OH+]` and `O=C=O`). Pass `--exact` to every `score` command
  (and to `path_rank.py`) for exact canonical-SMILES matching only.
- **Denominators.**
  - Step accuracy is computed over inputs for which at least one sample completed a valid step. Inputs
    with no valid sample are listed in `run_info.json` (`no_valid_sample_indices`) and are not counted.
  - Product accuracy excludes reactions whose sampling raised an error (`failed_indices`).
  - Path rank drops routes containing a step without a result, reactions left with no complete route,
    and the reaction IDs given by `--exclude-ids`.

  The "n scored" column above shows the effect.
- **Ranking.** Step candidates are grouped by their *arrow set*, so two arrow sets that give the same
  molecule are separate candidates. Path rank uses dense ranks: candidates with the same frequency
  share a rank.
- **Sampling limits.** A step that needs more than 8 single-electron moves cannot be produced by the
  step benchmark. During linear pathway sampling, the reverse-move check only sees the current move,
  so trajectories end when the model predicts stop or reaches 100 moves.
