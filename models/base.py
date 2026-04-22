from abc import ABC, abstractmethod
from argparse import ArgumentParser
import sys
from typing import Any, Dict, Optional, Callable, Type, TypeVar, Union
from utils.logging import LOGGER
from utils.config import load_config
from vpr_datasets import HFDatasetProvider


T = TypeVar("T", bound="VPRModel")
ScriptFn = Callable[[T], Any]
_MODEL_REGISTRY: Dict[str, Type["VPRModel"]] = {}
_SCRIPT_REGISTRY: Dict[str, Dict[str, ScriptFn]] = {}


class VPRModel(ABC):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config: Dict[str, Any] = config or {}
        self.data: Optional[HFDatasetProvider] = None

    def __getattr__(self, name: str):
        data = object.__getattribute__(self, "data")

        if hasattr(data, name):
            return getattr(data, name)

        raise AttributeError(f"{type(self).__name__} has no attribute {name}")

    @abstractmethod
    def init_argparse(self, parser: ArgumentParser): ...

    def set_config(self, config: Union[str, Dict[str, Any]]):
        if isinstance(config, str):
            cfg = load_config(config)
        else:
            cfg = config
        self.config = cfg["config"]
        LOGGER.info(
            f"Loaded config for {self._model_name}. The model parameters are: {self.config}"
        )

    def set_dataset(self, dataset: HFDatasetProvider):
        self.data = dataset

    def run_script(self, script_name: str):
        model: Optional[str] = getattr(self, "_model_name", None)

        if model is None:
            raise KeyError(f"Model {model} not registered")

        if script_name not in _SCRIPT_REGISTRY[model]:
            raise KeyError(f"Script {script_name} not found for model {model}")

        method: ScriptFn = _SCRIPT_REGISTRY[model][script_name]

        log_msg = getattr(method, "_log_message", None)
        if log_msg:
            LOGGER.info(log_msg)
        else:
            LOGGER.info(f"Running script {script_name} from the model {model}")

        try:
            return method(self)
        except Exception:
            LOGGER.exception(f"Error in script {script_name}")
            sys.exit(1)

    def run_pipeline(self, *script_names: str):
        results = {}

        LOGGER.info(
            f"Pipeline execution starts for the scripts: {', '.join(script_names)}"
        )

        for script_name in script_names:
            results[script_name] = self.run_script(script_name)

        return results

    def run_scripts_from_file(self, path: str):
        cfg = load_config(path)

        if cfg["model"] != self._model_name:
            raise ValueError(
                f"Config model {cfg['model']} does not match {self._model_name}"
            )

        self.config = cfg["config"]
        LOGGER.info(f"Loaded config for {self._model_name} from {path}")

        return self.run_pipeline(*cfg["scripts"])


def register_model(model_name: str):
    def wrapper(cls: VPRModel):
        cls._model_name = model_name
        _MODEL_REGISTRY[model_name] = cls
        _SCRIPT_REGISTRY[model_name] = {}

        for attr_name in dir(cls):
            attr = getattr(cls, attr_name)
            if hasattr(attr, "_script_name"):
                script_name = getattr(attr, "_script_name")
                _SCRIPT_REGISTRY[model_name][script_name] = attr

        return cls

    return wrapper


def script(name: str, log_message: Optional[str] = None):
    def decorator(func):
        setattr(func, "_script_name", name)
        setattr(func, "_log_message", log_message)
        return func

    return decorator
