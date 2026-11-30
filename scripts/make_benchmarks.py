"""Build the benchmark files from FlowER's test split (see docs/data.md)."""

import collections
import json
import pathlib

import click

from bookkeeper.utils.preprocess import parse_step_line


def read_steps(path: pathlib.Path) -> "collections.OrderedDict[str, list[tuple[str, str]]]":
    """reaction_id -> [(state_t, state_t+1), ...] in file order."""
    steps: collections.OrderedDict[str, list[tuple[str, str]]] = collections.OrderedDict()
    with path.open() as f:
        for line in f:
            if (parsed := parse_step_line(line)) is not None:
                mech, rxn = parsed
                a, b = mech.split(">>")
                steps.setdefault(rxn, []).append((a, b))
    return steps


def enumerate_routes(edges: list[tuple[str, str]]) -> list[tuple[str, ...]]:
    """All simple paths from start states to terminal states, in a deterministic order."""
    succ: dict[str, list[str]] = collections.defaultdict(list)
    indeg: collections.Counter[str] = collections.Counter()
    for a, b in dict.fromkeys(edges):  # de-duplicate repeated steps, keep order
        if a != b:
            succ[a].append(b)
            indeg[b] += 1
    terminal_loop = {a for a, b in edges if a == b}
    starts = [n for n in dict.fromkeys(a for a, _ in edges) if indeg[n] == 0]

    routes: list[tuple[str, ...]] = []

    def dfs(path: list[str]) -> None:
        node = path[-1]
        if (node in terminal_loop or not succ[node]) and len(path) > 1:
            routes.append(tuple(path))
        for nxt in succ[node]:
            if nxt not in path:
                dfs(path + [nxt])

    for s in starts:
        dfs([s])
    return routes


@click.command()
@click.option("--flower-data", type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path), default="data")
@click.option(
    "--manifest", type=click.Path(exists=True, path_type=pathlib.Path), default="data/benchmarks/manifest.json"
)
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=pathlib.Path), default="data/benchmarks")
def main(flower_data, manifest, out_dir):
    spec = json.loads(manifest.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    test = read_steps(flower_data / "flower_new_dataset" / "test.txt")
    routes = {rxn: enumerate_routes(edges) for rxn, edges in test.items()}
    with (out_dir / "test_pathways.txt").open("w") as f:
        for rxn, rs in routes.items():
            for r in rs:
                f.write(">>".join(r) + "|" + rxn + "\n")
    print(f"test_pathways.txt: {sum(map(len, routes.values()))} routes, {len(routes)} reactions")

    n_steps = 0
    with (out_dir / "balanced_pathways.txt").open("w") as fp, (out_dir / "balanced_steps.txt").open("w") as fs:
        for rxn, idx in spec["balanced_routes"]:
            route = routes[rxn][idx]
            fp.write(">>".join(route) + "|" + rxn + "\n")
            for a, b in zip(route[:-1], route[1:]):
                fs.write(f"{a}>>{b}|{rxn}\n")
                n_steps += 1
    print(f"balanced_pathways.txt / balanced_steps.txt: {len(spec['balanced_routes'])} reactions, {n_steps} steps")


if __name__ == "__main__":
    main()
