import os
from os import PathLike
from pathlib import Path
from typing import Optional, Protocol, Dict, List
import numpy as np
from datasets import (
    Dataset as HFDataset,
    DatasetDict,
    Features,
    Image as HFImage,
    Sequence,
    Value,
)
from argparse import ArgumentParser
from utils.config import DATASET_ROOT
from utils.logging import LOGGER
from natsort import natsorted
from utils.loading import load_and_concatenate


class HFDatasetProvider(Protocol):
    database_path: str
    query_path: str
    gt_path: Optional[str]
    ds: Optional[DatasetDict]

    def init_argparse(self, parser: ArgumentParser) -> None: ...

    def get_dataset(self) -> DatasetDict | HFDataset: ...

    def update_dataset(self, new_ds: DatasetDict) -> None: ...

    @property
    def dataset_name(self): ...

    @property
    def database_split_name(self): ...

    @property
    def query_split_name(self): ...

    def load_dataset(
        self,
        paths: List[PathLike] | PathLike,
        load_only_ref: bool = False,
        splits: list[str] | None = None,
    ) -> DatasetDict | HFDataset: ...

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
        self.ds = None

    def init_argparse(self, parser: ArgumentParser) -> None: ...

    def get_dataset(self) -> HFDataset | DatasetDict:
        if self.ds:
            return self.ds

        db_paths = natsorted(os.listdir(self.database_path))
        q_paths = natsorted(os.listdir(self.query_path))
        gt = (
            [[i] for i in range(len(q_paths))]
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

    def update_dataset(self, new_ds: DatasetDict) -> None:
        self.ds = new_ds

    @property
    def dataset_name(self):
        return Path(self.database_path).parts[-3]

    @property
    def database_split_name(self):
        return Path(self.database_path).name

    @property
    def query_split_name(self):
        return Path(self.query_path).name

    def load_dataset(
        self,
        paths: List[PathLike] | PathLike,
        load_only_ref: bool = False,
        splits: list[str] | None = None,
    ) -> HFDataset | DatasetDict:
        paths = paths if isinstance(paths, (list, tuple)) else [paths]

        if splits:
            self.ds = DatasetDict()
            for split in splits:
                self.ds[split] = load_and_concatenate(
                    *[Path(p) / self.dataset_name / split for p in paths]
                )
            return self.ds

        ref_name = Path(self.database_path).name
        ref = load_and_concatenate(
            *[Path(p) / self.dataset_name / ref_name for p in paths]
        )

        if load_only_ref:
            self.ds = ref
            return self.ds

        query_name = Path(self.query_path).name
        query = load_and_concatenate(
            *[Path(p) / self.dataset_name / query_name for p in paths]
        )
        self.ds = DatasetDict({"database": ref, "queries": query})
        return self.ds

    def save_dataset(
        self,
        path: Optional[PathLike] = None,
        columns: Optional[List] = None,
    ) -> None:
        path = Path(path)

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
                dataset_to_save = DatasetDict(
                    {
                        split_name: split.select_columns(columns)
                        for split_name, split in self.ds.items()
                    }
                )
        else:
            dataset_to_save = self.ds
            
        if "database" in dataset_to_save:
            ref_name = Path(self.database_path).name
            query_name = Path(self.query_path).name
            ref_path = Path(path) / self.dataset_name / ref_name
            query_path = Path(path) / self.dataset_name / query_name

            dataset_to_save["database"].save_to_disk(ref_path)
            LOGGER.info(
                f"Dataset split {ref_name} saved at '{ref_path}' with columns: {columns or 'all'}"
            )
            dataset_to_save["queries"].save_to_disk(query_path)
            LOGGER.info(
                f"Dataset split {query_name} saved at '{query_path}' with columns: {columns or 'all'}"
            )
        else: 
            for split in dataset_to_save:
                split_path = Path(path) / self.dataset_name / split
                dataset_to_save[split].save_to_disk(split_path)
                LOGGER.info(
                    f"Dataset split {split} saved at '{split_path}' with columns: {columns or 'all'}"
                )


class SplitDatasetProvider(BaseDatasetProvider):
    def __init__(
        self,
        dataset: str,
        splits: list[str] = [],
        database: str | None = None,
        query: str | None = None,
    ):
        self.base_path = Path(DATASET_ROOT) / dataset / "data"
        self.splits = splits

        has_splits = bool(splits)
        has_db_and_query = database is not None and query is not None
        if has_splits == has_db_and_query:
            raise ValueError(
                "Either provide 'splits' or both 'database' and 'query', but not both."
            )
        if has_db_and_query:
            database_path = self.base_path / database
            query_path = self.base_path / query
            self.splits.append(database)
            self.splits.append(query)
        else:
            database_path = self.base_path / splits[0]
            query_path = self.base_path / "dummy"

        super().__init__(database_path, query_path, None)

    def init_argparse(self, parser: ArgumentParser) -> None: ...

    def get_dataset(self) -> HFDataset | DatasetDict:
        if self.ds:
            return self.ds

        common_features = Features(
            {
                "image": HFImage(),
                "index": Value("int64"),
                "rel_path": Value("string"),
            }
        )

        self.ds = DatasetDict()

        for split in self.splits:
            paths = natsorted(os.listdir(self.base_path / split))
            split_ds = HFDataset.from_dict(
                {
                    "image": [os.path.join(self.base_path / split, p) for p in paths],
                    "index": list(range(len(paths))),
                    "rel_path": paths,
                },
                features=common_features.copy(),
            )
            self.ds[split] = split_ds

        return self.ds


def create_dataset(dataset_path, query_path, gt_path):
    provider = BaseDatasetProvider(dataset_path, query_path, gt_path)
    return provider.get_dataset()


def create_split_dataset(
    dataset: str,
    splits: list[str] = [],
    database: str | None = None,
    query: str | None = None,
):
    provider = SplitDatasetProvider(dataset, splits, database, query)
    return provider
