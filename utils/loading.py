from pathlib import Path
import uuid

from datasets import (
    load_from_disk,
    concatenate_datasets,
    Dataset,
    IterableDataset,
)
import h5py
import numpy as np
from utils.logging import LOGGER
from os import PathLike


class H5IterableDataset(IterableDataset):
    def __init__(self, h5_path):
        self.path = h5_path

    def __iter__(self):
        with h5py.File(self.path, "r") as f:
            first_key = list(f.keys())[0]
            num_elements = f[first_key].shape[0]
            for i in range(num_elements):
                yield {k: np.asarray(f[k][i]) for k in f.keys()}

    def __len__(self):
        with h5py.File(self.path, "r") as f:
            first_key = next(iter(f.keys()))
            length = len(f[first_key])
        return length


def load_h5_as_dataset(path: PathLike, no_cache=True) -> Dataset:
    generator = H5IterableDataset(path)
    # disable_progress_bars()
    LOGGER.info("Loading dataset, split or feature from h5. This may take a while...")
    ds = Dataset.from_generator(
        lambda: generator, fingerprint=str(uuid.uuid4()) if no_cache else None
    )
    LOGGER.info("Dataset, split or feature loaded")
    # enable_progress_bars()
    return ds


def load_any_dataset(path: PathLike) -> Dataset:
    path = Path(path)

    if path.is_dir():
        return load_from_disk(path)

    if path.exists() and path.suffix:
        ext = path.suffix.lower()
        if ext == ".parquet":
            return Dataset.from_parquet(path.as_uri())
        elif ext == ".arrow":
            return Dataset.from_file(path)
        elif ext in [".h5", ".hdf5"]:
            return load_h5_as_dataset(path)
        else:
            raise ValueError(f"Unsupported file type: {path}")

    supported_exts = [".parquet", ".arrow", ".h5", ".hdf5"]
    for ext in supported_exts:
        candidate = path.with_suffix(ext)
        if candidate.exists():
            return load_any_dataset(candidate)
    raise FileNotFoundError(
        f"No dataset file found for '{path}' with supported extensions: {supported_exts}"
    )


def load_and_concatenate(*paths: PathLike) -> Dataset:
    ds = [load_any_dataset(p) for p in paths]
    return concatenate_datasets(ds, axis=1) if len(ds) > 1 else ds[0]
