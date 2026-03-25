import json
import hashlib
from typing import Any, Dict


def generate_experiment_id(config: Dict[str, Any]) -> str:
    def _normalize(obj: Any):
        if isinstance(obj, dict):
            return {k: _normalize(obj[k]) for k in sorted(obj)}
        elif isinstance(obj, list):
            return [_normalize(x) for x in obj]
        else:
            return obj

    normalized = _normalize(config)

    config_str = json.dumps(normalized, separators=(",", ":"), ensure_ascii=True)

    return hashlib.sha256(config_str.encode("utf-8")).hexdigest()[:12]
