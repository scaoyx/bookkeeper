"""Build LMDB datasets from step files."""

import pathlib
import pickle
from collections.abc import Iterator
from typing import cast

import joblib
import lmdb
from tqdm.auto import tqdm

from .lmdb_dataset import MAP_SIZE, MechanisticData, parse_mechanistic_data


def parse_step_line(line: str) -> tuple[str, str] | None:
    """``state_t>>state_t+1|...|reaction_id`` -> (step, reaction_id); middle fields are ignored."""
    parts = line.strip().split("|")
    if len(parts) < 2 or ">>" not in parts[0]:
        return None
    return parts[0], parts[-1]


def _task_generator(in_path: pathlib.Path):
    counter: dict[str, int] = {}
    with in_path.open("r") as f:
        for i, line in enumerate(tqdm(f, desc="Reading input file")):
            parsed = parse_step_line(line)
            if parsed is None:
                print(f"Invalid line {i}: {line.strip()[:80]}")
                continue
            mech_str, reaction_id = parsed
            step_index = counter.get(reaction_id, 0)
            counter[reaction_id] = step_index + 1
            yield (reaction_id, step_index, mech_str)


def preprocess_dataset(in_path: pathlib.Path, out_path: pathlib.Path, n_jobs: int = -1) -> None:
    """Convert a step file into an LMDB keyed ``<reaction_id>_<k>`` (k-th step of that reaction); resumable."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.Environment(str(out_path), map_size=MAP_SIZE, subdir=False, readonly=False)
    f_keys = out_path.with_suffix(".keys").open("w")

    all_tasks: list[tuple[str, int, str]] = []
    count_exist = 0
    with env.begin(write=False) as txn:
        for task in _task_generator(in_path):
            key = f"{task[0]}_{task[1]}"
            if txn.get(key.encode()) is not None:
                f_keys.write(key + "\n")
                count_exist += 1
                continue
            all_tasks.append(task)
    print(f"Found {count_exist} existing entries in the database.")

    pipeline = cast(
        Iterator[MechanisticData | None],
        joblib.Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            joblib.delayed(parse_mechanistic_data)(*task) for task in all_tasks
        ),
    )

    txn = env.begin(write=True)
    pbar = tqdm(total=len(all_tasks))
    count_err = 0
    try:
        for i, data in enumerate(pipeline):
            pbar.update(1)
            pbar.set_postfix({"err": count_err})
            if data is None:
                count_err += 1
                continue
            key = f"{data.reaction_id}_{data.step_index}"
            txn.put(key.encode(), pickle.dumps(data))
            f_keys.write(key + "\n")
            if i % 1000 == 0:
                txn.commit()
                txn = env.begin(write=True)
    except KeyboardInterrupt:
        print("Interrupted by user, committing remaining data...")

    txn.commit()
    env.close()
    f_keys.close()
