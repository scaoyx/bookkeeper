"""Shard evaluation across devices."""

import multiprocessing as mp
from collections.abc import Callable, Sequence
from typing import Any

import torch


def _shard_entry(worker: Callable[..., Any], queue: Any, start: int, end: int, device: str, seed: int, args: tuple):
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    queue.put(worker(start, end, device, *args))


def run_sharded(
    worker: Callable[..., Any],
    num_items: int,
    devices: Sequence[str],
    args: tuple = (),
    seed: int = 2026,
) -> list[Any]:
    """Run ``worker(start, end, device, *args)`` on contiguous shards of ``range(num_items)``, one per device.

    Multiple devices use spawned processes, so ``worker`` must be a module-level function.
    """
    bounds = [(num_items * k // len(devices), num_items * (k + 1) // len(devices)) for k in range(len(devices))]
    if len(devices) == 1:
        torch.manual_seed(seed)
        return [worker(0, num_items, devices[0], *args)]

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = []
    for k, (device, (start, end)) in enumerate(zip(devices, bounds)):
        p = ctx.Process(target=_shard_entry, args=(worker, queue, start, end, device, seed + k, args))
        p.start()
        procs.append(p)
    results = [queue.get() for _ in procs]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with status {p.exitcode}")
    return results


def parse_devices(device: str, gpu_ids: str | None) -> list[str]:
    """``--gpu-ids 0,1,2`` -> ``["cuda:0", "cuda:1", "cuda:2"]``; otherwise ``[device]``."""
    if gpu_ids:
        return [f"cuda:{int(g)}" for g in gpu_ids.split(",") if g.strip()]
    return [device]
