import os
from pathlib import Path

import yaml


PATH_KEYS = {
    "checkpoint_path",
    "eval_cache",
    "eval_data_root",
    "input_path",
}


def load_eval_config(config_path, require_checkpoint=True):
    config_path = Path(os.path.expandvars(str(config_path))).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = _expand_env_vars(yaml.safe_load(file) or {})

    required_keys = ["eval_data_root", "eval_cache"]
    if require_checkpoint:
        required_keys.insert(0, "checkpoint_path")
    for key in required_keys:
        if key not in config:
            raise KeyError(f"missing required eval config key: {key}")

    config = _resolve_paths(config, config_path.parent)
    config["config_path"] = str(config_path)
    return config


def _resolve_paths(value, base_dir, key=None):
    if isinstance(value, dict):
        return {
            item_key: _resolve_paths(item, base_dir, item_key)
            for item_key, item in value.items()
        }
    if isinstance(value, list):
        return [_resolve_paths(item, base_dir, key) for item in value]
    if isinstance(value, str) and (key in PATH_KEYS or str(key).endswith("_path")):
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (base_dir / path).resolve())
    return value


def _expand_env_vars(value):
    if isinstance(value, dict):
        return {key: _expand_env_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value
