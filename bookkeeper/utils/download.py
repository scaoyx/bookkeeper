"""Checksummed file download."""

import hashlib
import pathlib

import requests
from tqdm.auto import tqdm


def sha256sum(path: pathlib.Path, block_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(block_size):
            h.update(chunk)
    return h.hexdigest()


def download(remote: str, local: str | pathlib.Path, desc: str = "Downloading", sha256: str | None = None) -> None:
    """Stream ``remote`` to ``local`` (via a ``.part`` file), optionally verifying its SHA-256."""
    local = pathlib.Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    with requests.get(remote, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tmp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                pbar.update(len(chunk))
    if sha256 is not None and (digest := sha256sum(tmp)) != sha256:
        tmp.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {remote}: expected {sha256}, got {digest}")
    tmp.rename(local)
