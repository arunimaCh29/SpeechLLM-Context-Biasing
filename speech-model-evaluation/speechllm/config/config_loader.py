"""
Configuration loader — reads config.yaml, resolves environment variables,
provides typed access used by every other module.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from speechllm.logger import get_logger

logger = get_logger(__name__, "config.log")

_ENV_PATTERN = re.compile(r"\$\{(\w+)(?::-(.*?))?\}")


def _resolve_env_vars(value: Any) -> Any:
    """Recursively replace ${ENV_VAR} or ${ENV_VAR:-default} placeholders."""
    if isinstance(value, str):

        def _replacer(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        return _ENV_PATTERN.sub(_replacer, value)
    elif isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


class Config:
    """Thin wrapper around the parsed YAML dictionary."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    @property
    def secrets(self) -> Dict[str, str]:
        return self._data["secrets"]

    @property
    def models(self) -> Dict[str, Any]:
        return self._data["models"]

    @property
    def paths(self) -> Dict[str, str]:
        return self._data["paths"]

    @property
    def personas_cfg(self) -> Dict[str, Any]:
        return self._data["personas"]

    @property
    def languages(self) -> Dict[str, Any]:
        return self._data["languages"]

    @property
    def entity_types(self) -> Dict[str, Any]:
        return self._data["entity_types"]

    @property
    def pipeline(self) -> Dict[str, Any]:
        return self._data["pipeline"]

    @property
    def ray_cfg(self) -> Dict[str, Any]:
        return self._data["ray"]

    @property
    def prompts(self) -> Dict[str, Any]:
        return self._data["prompts"]

    @property
    def logging_cfg(self) -> Dict[str, Any]:
        return self._data["logging"]

    @property
    def tts_server(self) -> Dict[str, Any]:
        return self._data["tts_server"]

    @property
    def retrieval(self) -> Dict[str, Any]:
        return self._data.get("retrieval", {})

    @property
    def raw(self) -> Dict[str, Any]:
        return self._data

    def ensure_directories(self) -> None:
        """Create every output directory referenced in paths."""
        for key, path_str in self.paths.items():
            p = Path(path_str)
            target = p.parent if p.suffix else p
            if key == "pod_path":
                continue
            target.mkdir(parents=True, exist_ok=True)
        Path(self.paths.get("intermediate_dir", "data/generated/intermediate")).mkdir(
            parents=True, exist_ok=True
        )


def load_config(path: Optional[str] = None) -> Config:
    if path is None:
        path = os.environ.get("CONFIG_PATH", "config/config.yaml")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    resolved = _resolve_env_vars(raw)
    cfg = Config(resolved)

    cfg.ensure_directories()
    logger.info("Configuration loaded from %s", path)
    return cfg
