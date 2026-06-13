import importlib
import pkgutil
import os
from .base import (
    _DATASET_REGISTRY,
    HFDatasetProvider,
    create_dataset,
    create_split_dataset,
)


_providers_path = os.path.dirname(__file__)

for module_info in pkgutil.iter_modules([_providers_path]):
    name = module_info.name
    is_pkg = module_info.ispkg

    if is_pkg:
        importlib.import_module(f"{__package__}.{name}.dataset")


class DatasetFacade:
    @staticmethod
    def list_available() -> list[str]:
        return list(_DATASET_REGISTRY.keys())

    @staticmethod
    def get(name: str) -> HFDatasetProvider:
        if name not in _DATASET_REGISTRY:
            raise KeyError(
                f"Dataset '{name}' not found. Available datasets: {DatasetFacade.list_available()}"
            )
        return _DATASET_REGISTRY[name]


__all__ = [
    "DatasetFacade",
    "HFDatasetProvider",
    "create_dataset",
    "create_split_dataset",
]
