"""Dataset loading helpers shared by generation scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, cast

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def _resolve_data_files(value: Any) -> Any:
    if isinstance(value, str):
        return str(_resolve_repo_path(value))
    if isinstance(value, list):
        return [_resolve_data_files(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_resolve_data_files(item) for item in value)
    if isinstance(value, dict):
        return {key: _resolve_data_files(item) for key, item in value.items()}
    return value


def load_configured_dataset(ds_cfg: Dict[str, Any]) -> Dataset:
    """Load a dataset described by a project dataset config.

    Configs can point either to a Hugging Face dataset via ``hf_path`` or to a
    local ``datasets.save_to_disk`` artifact via ``load_from_disk: true`` and
    ``disk_path``. The returned object is always one concrete split.

    Platform override: if env var ``INPUT_IN_DATASET`` points to an existing
    directory, the loader forces ``load_from_disk`` mode regardless of
    ``ds_cfg`` — used when the platform delivers a pre-saved dataset artifact.
    """
    import os

    split = ds_cfg.get("split")

    platform_disk_path = os.environ.get("INPUT_IN_DATASET", "").strip()
    if platform_disk_path and os.path.isdir(platform_disk_path):
        dataset = load_from_disk(platform_disk_path)
        if isinstance(dataset, DatasetDict):
            if not split:
                raise ValueError("DatasetDict config must define split.")
            if split not in dataset:
                available = sorted(dataset.keys())
                raise KeyError(
                    f"Split '{split}' not found in {platform_disk_path}. "
                    f"Available: {available}"
                )
            return dataset[split]
        return dataset

    if platform_disk_path and os.path.isfile(platform_disk_path):
        suffix = Path(platform_disk_path).suffix.lower()
        if suffix in {".json", ".jsonl"}:
            dataset = cast(
                Dataset,
                load_dataset("json", data_files=platform_disk_path, split="train"),
            )
            return dataset
        if suffix == ".csv":
            dataset = cast(
                Dataset,
                load_dataset("csv", data_files=platform_disk_path, split="train"),
            )
            return dataset
        raise ValueError(
            f"INPUT_IN_DATASET points to unsupported file type: {suffix} "
            f"(expected .json, .jsonl or .csv)"
        )

    if ds_cfg.get("load_from_disk"):
        disk_path = ds_cfg.get("disk_path") or ds_cfg.get("hf_path")
        if not disk_path:
            raise ValueError("Dataset config with load_from_disk=true must define disk_path.")

        dataset = load_from_disk(str(_resolve_repo_path(str(disk_path))))
        if isinstance(dataset, DatasetDict):
            if not split:
                raise ValueError("DatasetDict config must define split.")
            if split not in dataset:
                available = sorted(dataset.keys())
                raise KeyError(f"Split '{split}' not found in {disk_path}. Available: {available}")
            return dataset[split]
        return dataset

    hf_path = ds_cfg.get("hf_path")
    if not hf_path:
        raise ValueError("Dataset config must define hf_path or load_from_disk=true.")

    load_kwargs: Dict[str, Any] = {}
    if ds_cfg.get("data_files") is not None:
        load_kwargs["data_files"] = _resolve_data_files(ds_cfg["data_files"])
    if ds_cfg.get("data_dir") is not None:
        load_kwargs["data_dir"] = str(_resolve_repo_path(str(ds_cfg["data_dir"])))
    if ds_cfg.get("trust_remote_code") is not None:
        load_kwargs["trust_remote_code"] = bool(ds_cfg["trust_remote_code"])

    hf_config = ds_cfg.get("hf_config")
    if hf_config:
        return cast(Dataset, load_dataset(str(hf_path), hf_config, split=split, **load_kwargs))
    return cast(Dataset, load_dataset(str(hf_path), split=split, **load_kwargs))
