from typing import Dict, Any, List, TypedDict
import yaml


DATASET_ROOT = "vpr_datasets"
GT_ROOT = ""


class RunConfig(TypedDict):
    model: str
    version: str
    config: Dict[str, Any]
    scripts: List[str]


def load_config(path: str) -> RunConfig:
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError("Config must be a dictionary")

    if "model" not in data or not isinstance(data["model"], str):
        raise ValueError("Missing or invalid 'model' field")

    if "version" not in data or not isinstance(data["version"], str):
        raise ValueError("Missing or invalid 'version' field")

    cfg = data.get("config", {})
    if not isinstance(cfg, dict):
        raise ValueError("'config' must be a dictionary")

    if "scripts" not in data or not isinstance(data["scripts"], list):
        raise ValueError("Missing or invalid 'scripts' field")

    scripts = data["scripts"]

    if not all(isinstance(s, str) for s in scripts):
        raise ValueError("All scripts must be strings")

    return {
        "model": data["model"],
        "version": data["version"],
        "config": cfg,
        "scripts": scripts,
    }
