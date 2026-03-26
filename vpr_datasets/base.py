import os
from pathlib import Path
from typing import Optional, Protocol, Dict, Union
import numpy as np
from datasets import (
    Dataset as HFDataset,
    DatasetDict,
    Features,
    Image as HFImage,
    List,
    Sequence,
    Value,
    load_from_disk,
)
from argparse import ArgumentParser
from utils.logging import LOGGER
from natsort import natsorted


class HFDatasetProvider(Protocol):
    database_path: str
    query_path: str
    gt_path: Optional[str]
    data: Optional[DatasetDict]

    def init_argparse(self, parser: ArgumentParser) -> None: ...

    def get_dataset(self) -> DatasetDict: ...

    def load_dataset(self, path: Optional[str] = None) -> DatasetDict | HFDataset: ...

    def save_dataset(
        self,
        path: Optional[str] = None,
        columns: Optional[List] = None,
        overwrite: bool = False,
    ) -> None: ...


_DATASET_REGISTRY: Dict[str, HFDatasetProvider] = {}


def register_dataset(name: str):
    def wrapper(cls: HFDatasetProvider):
        cls._dataset_name = name
        _DATASET_REGISTRY[name] = cls()
        return cls

    return wrapper


class BaseDatasetProvider:
    def __init__(self, database_path: str, query_path: str, gt_path: str | None):
        self.database_path = database_path
        self.query_path = query_path
        self.gt_path = gt_path
        self.data = None

    def init_argparse(self, parser: ArgumentParser) -> None: ...

    def get_dataset(self) -> DatasetDict:
        if self.data:
            return self.data

        db_paths = natsorted(os.listdir(self.database_path))
        q_paths = natsorted(os.listdir(self.query_path))
        gt = (
            [[i] for i in range(len(db_paths))]
            if self.gt_path is None
            else np.load(self.gt_path, allow_pickle=True)
        )

        common_features = Features(
            {
                "image": HFImage(),
                "index": Value("int64"),
                "rel_path": Value("string"),
            }
        )

        db_ds = HFDataset.from_dict(
            {
                "image": [os.path.join(self.database_path, p) for p in db_paths],
                "index": list(range(len(db_paths))),
                "rel_path": db_paths,
            },
            features=common_features,
        )

        q_features = common_features.copy()
        q_features["gt_indices"] = Sequence(Value("int32"))

        query_ds = HFDataset.from_dict(
            {
                "image": [os.path.join(self.query_path, p) for p in q_paths],
                "index": list(range(len(q_paths))),
                "rel_path": q_paths,
                "gt_indices": list(gt),
            },
            features=q_features,
        )

        self.ds = DatasetDict({"database": db_ds, "queries": query_ds})
        return self.ds

    def load_dataset(self, path: Optional[str] = None) -> Union[HFDataset, DatasetDict]:
        if path is None:
            path = f"results/{self._dataset_name}"
        self.ds = load_from_disk(path)
        return self.ds

    def save_dataset(
        self,
        path: Optional[str] = None,
        columns: Optional[List] = None,
        overwrite: bool = False,
    ) -> None:
        path = Path(path)

        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Dataset already exists at '{path}', set overwrite=True to replace"
            )

        if columns is not None:
            if isinstance(self.ds, HFDataset):
                missing = [c for c in columns if c not in self.ds.column_names]
                if missing:
                    raise ValueError(f"Columns not found in dataset: {missing}")
                dataset_to_save = self.ds.select_columns(columns)
            else:
                for split, data in self.ds.items():
                    missing = [c for c in columns if c not in data.column_names]
                    if missing:
                        raise ValueError(
                            f"Columns not found in split '{split}': {missing}"
                        )
                dataset_to_save = self.ds.map(lambda x: {k: x[k] for k in columns})
        else:
            dataset_to_save = self.ds

        dataset_to_save.save_to_disk(str(path))
        LOGGER.info(f"Dataset saved at {path} with columns: {columns or 'all'}")


def create_dataset(dataset_path, query_path, gt_path):
    provider = BaseDatasetProvider(dataset_path, query_path, gt_path)
    return provider.get_dataset()
