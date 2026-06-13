import importlib
import pkgutil
import os
from .base import _MODEL_REGISTRY


_providers_path = os.path.dirname(__file__)

for module_info in pkgutil.iter_modules([_providers_path]):
    name = module_info.name
    is_pkg = module_info.ispkg

    if is_pkg:
        importlib.import_module(f"{__package__}.{name}.model")


class ModelFacade:
    @staticmethod
    def list_available() -> list[str]:
        return list(_MODEL_REGISTRY.keys())

    @staticmethod
    def get(name: str):
        if name not in _MODEL_REGISTRY:
            raise ValueError(
                f"Model '{name}' not found. Available models: {ModelFacade.list_available()}"
            )
        return _MODEL_REGISTRY[name]()


# __all__ = ["ModelFacade"]
