from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Tuple, TypedDict
import h5py
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
import numpy as np
import torch
from utils.logging import CONSOLE
from datasets import Dataset
import pyarrow as pa
import pyarrow.parquet as pq


def flush_parquet_buffer(
    writer, buffer: Dict[str, List[np.ndarray]], columns: List[str]
):
    if len(buffer[columns[0]]) == 0:
        return

    arrays = {}
    for col in columns:
        data = np.stack(buffer[col], axis=0)
        arrays[col] = pa.array(data.tolist())

        buffer[col] = []

    table = pa.Table.from_pydict(arrays)
    writer.write_table(table)


def save_and_process_parquet(
    dataset,
    process_fn: Callable,
    parquet_path: str,
    columns: List[str],
    chunk_size: int = 128,
    description: str = "Processing dataset",
):
    buffer = {col: [] for col in columns}
    writer = None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task(f"[green]{description}", total=len(dataset))

        for example in dataset:
            result = process_fn(example)

            for col in columns:
                arr = np.asarray(result[col])
                buffer[col].append(arr)

            if writer is None and len(buffer[columns[0]]) > 0:
                sample = {
                    col: pa.array([np.asarray(result[col]).tolist()]) for col in columns
                }
                schema = pa.schema([(k, v.type) for k, v in sample.items()])
                writer = pq.ParquetWriter(parquet_path, schema)

            # Flush chunk
            if len(buffer[columns[0]]) >= chunk_size:
                flush_parquet_buffer(writer, buffer, columns)

            progress.update(task, advance=1)

        # Final flush
        if writer is not None:
            flush_parquet_buffer(writer, buffer, columns)
            writer.close()


class ColumnConfig(TypedDict):
    dtype: Any
    shape: Tuple[int, ...]


def create_h5_dataset(
    file: h5py.File, config: Dict[str, ColumnConfig], chunk_size: int = 128
):
    for col in config:
        if col not in file:
            shape = (0, *config[col]["shape"])
            maxshape = (None, *config[col]["shape"])
            file.create_dataset(
                col,
                shape=shape,
                maxshape=maxshape,
                dtype=config[col]["dtype"],
                chunks=(chunk_size, *config[col]["shape"]),
                compression="gzip",
            )


def flush_h5_buffers(
    file: h5py.File,
    buffer: Dict[str, List[np.ndarray]],
    config: Dict[str, ColumnConfig],
) -> None:
    for col in config:
        if len(buffer[col]) > 0:
            data = np.stack(buffer[col], axis=0)
            ds = file[col]
            old_rows = ds.shape[0]
            ds.resize((old_rows + data.shape[0], *ds.shape[1:]))
            ds[old_rows:] = data
            buffer[col] = []


def process_and_save(
    dataset: Dataset,
    process_fn: Callable,
    h5_path: str,
    config: Dict[str, ColumnConfig],
    chunk_size: int = 64,
    description: str = "Processing...",
):
    Path(h5_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "a") as f:
        create_h5_dataset(file=f, config=config, chunk_size=chunk_size)
        buffer = {col: [] for col in config}
        num_of_current_chunks = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=CONSOLE,
        ) as progress:
            task = progress.add_task(f"[green]{description}", total=len(dataset))

            for example in dataset:
                result = process_fn(example)
                num_of_current_chunks += 1

                for col in config:
                    buffer[col].append(np.asarray(result[col]))

                if num_of_current_chunks >= chunk_size:
                    flush_h5_buffers(f, buffer, config)
                    num_of_current_chunks = 0

                progress.update(task, advance=1)

            flush_h5_buffers(f, buffer, config)


def process_and_save_variable_shape(
    dataset: Dataset,
    process_fn: Callable,
    h5_path: str,
    description: str = "Processing...",
):
    Path(h5_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=CONSOLE,
        ) as progress:
            task = progress.add_task(
                f"[green]{description}",
                total=len(dataset),
            )

            for idx, example in enumerate(dataset):
                result = process_fn(example)

                grp = f.create_group(str(idx))

                for key, value in result.items():
                    value = np.asarray(value)

                    grp.create_dataset(
                        key,
                        data=value,
                        compression="gzip",
                    )

                progress.update(task, advance=1)


class AsyncDataset(Dataset):
    def map_and_save(
        self,
        process_fn,
        path: str,
        config: Dict[str, ColumnConfig],
        chunk_size: int = 128,
        max_queue_size: int = 32,
        description: str = "Processing dataset",
    ):
        f = h5py.File(path, "a")
        create_h5_dataset(f, config=config, chunk_size=chunk_size)
        q = queue.Queue(maxsize=max_queue_size)

        def producer():
            for example in self:
                result = process_fn(example)
                for k in result:
                    if isinstance(result[k], torch.Tensor) and result[k].is_cuda:
                        result[k] = result[k].cpu()
                q.put(result)
            q.put(None)

        def flush_buffers(f, buffer, columns):
            for col in columns:
                if len(buffer[col]) > 0:
                    data = np.stack(buffer[col], axis=0)
                    ds = f[col]
                    old_rows = ds.shape[0]
                    ds.resize((old_rows + data.shape[0], *ds.shape[1:]))
                    ds[old_rows:] = data
                    buffer[col] = []

        def consumer():
            buffer = {col: [] for col in config}
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=None),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            ) as progress:
                task = progress.add_task(f"[green]{description}", total=len(self))
                while True:
                    result = q.get()
                    if result is None:
                        break
                    for col in config:
                        buffer[col].append(np.asarray(result[col]))
                    if len(buffer[config.keys()[0]]) >= chunk_size:
                        flush_buffers(f, buffer, config)
                    progress.update(task, advance=1)
                flush_buffers(f, buffer, config)

        t_prod = threading.Thread(target=producer)
        t_cons = threading.Thread(target=consumer)
        t_prod.start()
        t_cons.start()
        t_prod.join()
        t_cons.join()

        f.close()
