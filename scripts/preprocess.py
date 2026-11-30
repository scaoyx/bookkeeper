"""Convert step files into LMDB datasets (see docs/data.md)."""

import pathlib

import click

from bookkeeper.utils.preprocess import preprocess_dataset


@click.command()
@click.option(
    "--split",
    "splits",
    multiple=True,
    type=click.Choice(["train", "val", "test"]),
    help="FlowER split(s) to convert from --flower-dir into --out-dir.",
)
@click.option(
    "--flower-dir", type=click.Path(path_type=pathlib.Path), default="data/flower_new_dataset", show_default=True
)
@click.option("--out-dir", type=click.Path(path_type=pathlib.Path), default="data/processed", show_default=True)
@click.option("-i", "--in-path", type=click.Path(exists=True, path_type=pathlib.Path), default=None)
@click.option("-o", "--out-path", type=click.Path(path_type=pathlib.Path), default=None)
@click.option(
    "-n", "--n-jobs", type=int, default=-1, show_default=True, help="Parallel parsing jobs (-1 = all cores)."
)
def main(splits, flower_dir, out_dir, in_path, out_path, n_jobs):
    jobs: list[tuple[pathlib.Path, pathlib.Path]] = [(flower_dir / f"{s}.txt", out_dir / f"{s}.lmdb") for s in splits]
    if in_path is not None:
        jobs.append((in_path, out_path or out_dir / f"{in_path.stem}.lmdb"))
    if not jobs:
        raise click.UsageError("Pass --split and/or --in-path.")
    for src, dst in jobs:
        if not src.exists():
            raise click.FileError(str(src), "not found (see docs/data.md)")
        print(f"{src} -> {dst}")
        preprocess_dataset(src, dst, n_jobs=n_jobs)


if __name__ == "__main__":
    main()
