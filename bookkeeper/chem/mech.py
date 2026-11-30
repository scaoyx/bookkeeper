"""Mechanistic states as a fixed atom set plus a multiset of valence electrons."""

import dataclasses
import random
from collections.abc import Sequence
from typing import TypeAlias

from rdkit import Chem


@dataclasses.dataclass(frozen=True)
class Electron:
    """A valence electron, lone on atom ``a1`` (``a2 is None``) or shared by atoms ``a1`` and ``a2``."""

    a1: int
    a2: int | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Electron):
            return False
        return (self.a1, self.a2) in ((other.a1, other.a2), (other.a2, other.a1))

    def __hash__(self) -> int:
        return hash(frozenset((self.a1, self.a2)))

    def __lt__(self, other: "Electron") -> bool:
        return (self.a1, self.a2 or -1) < (other.a1, other.a2 or -1)

    def __repr__(self) -> str:
        atoms = [self.a1] if self.a2 is None else sorted((self.a1, self.a2))
        return "Electron(" + ", ".join(map(str, atoms)) + ")"

    def atoms(self) -> set[int]:
        return {self.a1} if self.a2 is None else {self.a1, self.a2}

    def is_adjacent(self, other: "Electron") -> bool:
        return bool(self.atoms() & other.atoms())


@dataclasses.dataclass(frozen=True, eq=True, unsafe_hash=True)
class Arrow:
    """Moves one electron from location ``src`` to location ``dst``."""

    src: Electron
    dst: Electron

    def __lt__(self, other: "Arrow") -> bool:
        if self.src != other.src:
            return self.src < other.src
        return self.dst < other.dst

    def next_is(self, other: "Arrow") -> bool:
        return self.dst.is_adjacent(other.src)


class Structure:
    """Atoms keyed by atom-map number, with the bond graph."""

    def __init__(self) -> None:
        self.atoms: dict[int, str] = {}
        self.bonds: dict[int, dict[int, Chem.rdchem.BondType]] = {}

    def count_atoms(self) -> int:
        return len(self.atoms)

    def add_atom(self, atom_idx: int, symbol: str) -> None:
        if atom_idx in self.atoms:
            raise KeyError(f"Atom {atom_idx} already exists.")
        self.atoms[atom_idx] = symbol

    def get_atomic_number(self, atom_idx: int) -> int:
        if atom_idx not in self.atoms:
            raise KeyError(f"Atom {atom_idx} not found.")
        return Chem.GetPeriodicTable().GetAtomicNumber(self.atoms[atom_idx])

    def get_valence_shell_capacity(self, atom_idx: int) -> int:
        return 2 if self.get_atomic_number(atom_idx) <= 2 else 8

    def add_bond(self, a1: int, a2: int, bt: Chem.rdchem.BondType) -> None:
        if a1 not in self.atoms or a2 not in self.atoms:
            raise KeyError(f"Atoms {a1} and/or {a2} not found.")
        if a1 == a2:
            raise ValueError("Cannot add bond between the same atom.")
        if a2 in self.bonds.get(a1, {}):
            raise KeyError(f"Bond {a1}-{a2} already exists.")
        self.bonds.setdefault(a1, {})[a2] = bt
        self.bonds.setdefault(a2, {})[a1] = bt

    def get_neighborhood(self, core: set[int], size: int) -> set[int]:
        """``size`` atoms grown breadth-first from ``core``, restarting at random atoms if disconnected."""
        if size >= self.count_atoms():
            return set(self.atoms.keys())
        neighborhood: list[int] = list(core)
        frontier: set[int] = set(core)
        visited: set[int] = set(core)
        while len(neighborhood) < size:
            if len(frontier) == 0:
                new_seed = random.choice(list(set(self.atoms.keys()) - visited))
                frontier.add(new_seed)
                visited.add(new_seed)
                neighborhood.append(new_seed)

            new_frontier: set[int] = set()
            for atom_idx in frontier:
                for nbr in self.bonds.get(atom_idx, {}):
                    if nbr not in visited:
                        neighborhood.append(nbr)
                        new_frontier.add(nbr)
                        visited.add(nbr)
            frontier = new_frontier

        return set(neighborhood[:size])


class ElectronBag:
    """Multiset of electron locations."""

    def __init__(self, electrons: Sequence[Electron] | None = None) -> None:
        self.electron_count: dict[Electron, int] = {}
        for e in electrons or []:
            self.add(e)

    def get_electrons(self) -> tuple[Electron, ...]:
        return tuple(sorted(self.iter_electrons()))

    def iter_electrons(self):
        for e, count in self.electron_count.items():
            for _ in range(count):
                yield e

    def copy(self) -> "ElectronBag":
        return ElectronBag(self.get_electrons())

    def add(self, electron: Electron) -> None:
        self.electron_count[electron] = self.electron_count.get(electron, 0) + 1

    def remove(self, electron: Electron, ignore_missing: bool = False) -> None:
        if electron in self.electron_count:
            if self.electron_count[electron] > 1:
                self.electron_count[electron] -= 1
            else:
                del self.electron_count[electron]
        elif not ignore_missing:
            raise KeyError(f"{electron} not found.")

    def count(self) -> int:
        return sum(self.electron_count.values())

    def count_by_atom(self, atom_idx: int) -> tuple[int, int]:
        """(lone, bonding) electrons on ``atom_idx``."""
        n_lone = 0
        n_bond = 0
        for e, count in self.electron_count.items():
            if atom_idx in e.atoms():
                if e.a2 is None:
                    n_lone += count
                else:
                    n_bond += count
        return n_lone, n_bond

    def diff(self, other: "ElectronBag") -> "ElectronBag":
        out = self.copy()
        for e in other.get_electrons():
            out.remove(e, ignore_missing=True)
        return out

    def push(self, arrow: Arrow) -> None:
        self.remove(arrow.src)
        self.add(arrow.dst)


def count_lone_electrons(a: Chem.Atom) -> int:
    v = Chem.GetPeriodicTable().GetNOuterElecs(a.GetAtomicNum())
    b = sum(bond.GetBondTypeAsDouble() for bond in a.GetBonds())
    return int(v - a.GetFormalCharge() - b - a.GetTotalNumHs())


BOND_ELECTRONS = {
    Chem.rdchem.BondType.SINGLE: 2,
    Chem.rdchem.BondType.DOUBLE: 4,
    Chem.rdchem.BondType.TRIPLE: 6,
    Chem.rdchem.BondType.AROMATIC: 3,
}


def parse_smiles(smiles: str) -> Chem.Mol:
    """Parse keeping explicit hydrogens, then kekulize."""
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    ps.sanitize = True
    mol = Chem.MolFromSmiles(smiles, ps)
    Chem.Kekulize(mol, clearAromaticFlags=False)
    return mol


def get_atom_and_electron_bags(mol: Chem.Mol) -> tuple[Structure, ElectronBag]:
    """Convert a kekulized, atom-mapped molecule to its structure and electron bag."""
    structure = Structure()
    electrons = ElectronBag()

    for atom in mol.GetAtoms():
        atom_map_idx = atom.GetIntProp("molAtomMapNumber")
        structure.add_atom(atom_map_idx, atom.GetSymbol())
        for _ in range(count_lone_electrons(atom)):
            electrons.add(Electron(atom_map_idx))

    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp("molAtomMapNumber")
        a2 = bond.GetEndAtom().GetIntProp("molAtomMapNumber")
        structure.add_bond(a1, a2, bond.GetBondType())
        for _ in range(BOND_ELECTRONS[bond.GetBondType()]):
            electrons.add(Electron(a1, a2))

    return structure, electrons


def _match_search(removed: tuple[Electron, ...], added: tuple[Electron, ...], prefix: tuple[int, ...] = ()):
    """Depth-first pairings of removed with added electrons that share an atom."""
    if len(removed) != len(added):
        raise ValueError("Removed and added must have the same length (mass conservation).")

    if len(prefix) == len(removed):
        yield [Arrow(removed[i], added[j]) for i, j in enumerate(prefix)]

    i = len(prefix)
    for j in range(len(added)):
        if j not in prefix and removed[i].is_adjacent(added[j]):
            yield from _match_search(removed, added, prefix + (j,))


def find_arrows(bag_src: ElectronBag, bag_dst: ElectronBag) -> list[Arrow]:
    """Arrows that turn ``bag_src`` into ``bag_dst`` (first valid pairing)."""
    removed = bag_src.diff(bag_dst).get_electrons()
    added = bag_dst.diff(bag_src).get_electrons()
    try:
        return next(_match_search(removed, added))
    except StopIteration:
        raise ValueError("No valid mapping found between removed and added electrons.")


def find_trajectories(arrows: list[Arrow]):
    """Chain arrows into electron-flow paths, breaking ties at random."""
    edges: dict[int, list[int]] = {}
    in_degrees = [0 for _ in arrows]
    for i, arrow_i in enumerate(arrows):
        for j, arrow_j in enumerate(arrows):
            if i != j and arrow_i != arrow_j and arrow_i.next_is(arrow_j):
                edges.setdefault(i, []).append(j)
                in_degrees[j] += 1

    not_visited: set[int] = set(range(len(arrows)))
    while len(not_visited) > 0:
        starters = [i for i in not_visited if in_degrees[i] == 0] or list(not_visited)
        start = random.choice(starters)
        not_visited.remove(start)

        traj: list[int] = [start]
        atoms_visited: set[int] = set()
        while True:
            last = traj[-1]
            atoms_visited.update(arrows[last].src.atoms())
            if last not in edges:
                break
            next_nodes = [
                n
                for n in edges[last]
                if n in not_visited and not atoms_visited & (arrows[n].src.atoms() | arrows[n].dst.atoms())
            ]
            if len(next_nodes) == 0:
                break
            traj.append(random.choice(next_nodes))
            atoms_visited.update(arrows[last].dst.atoms())
            not_visited.remove(traj[-1])

        yield [arrows[i] for i in traj]


AromaticMap: TypeAlias = dict[int, set[frozenset[int]]]


def get_atom_to_aromatic_ring_mapping(mol: Chem.Mol) -> AromaticMap:
    """Atom-map number -> aromatic rings (as atom sets) containing it."""
    out: AromaticMap = {}
    for bond_ring in mol.GetRingInfo().BondRings():
        bonds = [mol.GetBondWithIdx(b) for b in bond_ring]
        if not all(b.GetIsAromatic() for b in bonds):
            continue
        atom_set = frozenset(
            a.GetIntProp("molAtomMapNumber") for b in bonds for a in (b.GetBeginAtom(), b.GetEndAtom())
        )
        for atom_map_num in atom_set:
            out.setdefault(atom_map_num, set()).add(atom_set)
    return out


def get_aromatic_ring_of_electron(elec: Electron, arom_map: AromaticMap) -> set[frozenset[int]]:
    rings = arom_map.get(elec.a1, set())
    return rings if elec.a2 is None else rings & arom_map.get(elec.a2, set())


def parse_mechanistic_step(state_0: str, state_1: str):
    """Structure, initial electron bag, arrows and arrow trajectories of the step ``state_0>>state_1``."""
    mol_0 = parse_smiles(state_0)
    mol_1 = parse_smiles(state_1)
    if mol_0 is None or mol_1 is None:
        raise ValueError("Failed to parse SMILES strings.")

    arom_map_0 = get_atom_to_aromatic_ring_mapping(mol_0)
    arom_map_1 = get_atom_to_aromatic_ring_mapping(mol_1)
    structure, eb_0 = get_atom_and_electron_bags(mol_0)
    _, eb_1 = get_atom_and_electron_bags(mol_1)

    # Drop trivial resonance moves within one aromatic ring.
    arrows = [
        arrow
        for arrow in find_arrows(eb_0, eb_1)
        if not get_aromatic_ring_of_electron(arrow.src, arom_map_0)
        & get_aromatic_ring_of_electron(arrow.dst, arom_map_1)
    ]
    return structure, eb_0, arrows, list(find_trajectories(arrows))
