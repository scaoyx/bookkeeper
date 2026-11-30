# Concepts

This page connects the paper's formulation (Sec. 3) to the code.

## States: atoms + an electron bag (`bookkeeper/chem/mech.py`)

A mechanistic state is a fixed set of atoms (`Structure`, keyed by atom-map number) and a multiset of
valence electrons (`ElectronBag`). Each electron has a location (`Electron`): `Electron(i)` is a lone
electron on atom *i*, and `Electron(i, j)` is a bonding electron shared by atoms *i* and *j*
(`Electron(i, j) == Electron(j, i)`). Two bonding electrons make a single bond, four a double bond and
six a triple bond. `get_atom_and_electron_bags` converts a kekulized, atom-mapped RDKit molecule into
this representation, and `chem/to_mol.py` converts it back (formal charge = valence − lone − bonding/2).

## Arrows and elementary steps

An `Arrow(src, dst)` moves one electron, `E' = E − {src} + {dst}`, so atoms and the electron count
never change. An elementary step is an unordered set of arrows. For training data, `find_arrows`
recovers the arrows between two consecutive states from the multiset difference of their bags. It
pairs removed and added electrons that share an atom, and drops trivial resonance moves inside an
aromatic ring.

## Model (`bookkeeper/models/bookkeeper.py`)

Atom tokens (element embeddings) and electron tokens (embeddings of the two endpoint atom positions
plus a copy index for electrons at the same location) are encoded jointly by a bidirectional
transformer. One electron movement is factorized as

```
p(u | S) = p(source electron or STOP | S) · p(i | source, S) · p(j | source, i, S)
```

where `(i, j)` is the destination (`i == j` for a lone electron). Training (`get_loss`) uses a
multi-positive gate target over all remaining source electrons, plus cross-entropy on the destination
atoms.

## Shuffled-prefix supervision (`bookkeeper/featurizers.py`)

`PrefixArrowFeaturizer` shuffles the arrows of a step, applies a random-length prefix of them to the
input bag, and supervises the model on the remaining ones. The model therefore never depends on an
arbitrary arrow order within a concerted step. Endpoint order of two-atom locations is also randomized.

## Sampling (`bookkeeper/samplers.py`)

- **Elementary steps** (`Sampler.sample_steps`): sample one move at a time and accept the step as soon
  as every touched atom has (i) a nonzero electron count, (ii) an even number of bonding electrons and
  (iii) no more than its valence-shell capacity. Samples containing a move and its reverse are discarded.
- **Pathways** (`Sampler.sample_pathway`): sample moves linearly until the model predicts STOP.
- Candidates are ranked by **frequency** among the samples, not by model score.
