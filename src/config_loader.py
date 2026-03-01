"""
Unified YAML config loader for the experiment workspace.

Loads configs from the ``configs/`` directory, organized by category:

  configs/dataset/   – dataset definitions (HF path, columns, etc.)
  configs/model/     – model settings (name, dtype, sampling params)
  configs/prompt/    – prompt templates
  configs/runtime/   – runtime settings (output dir, seed, limit)
  configs/server/    – server / API settings

Usage::

    from config_loader import load_dataset_config, load_model_config, ...

    ds_cfg, ds_model_overrides = load_dataset_config("gsm8k")
    model_cfg = load_model_config("qwen2_5_math_1_5b")
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"

CATEGORIES = ("dataset", "model", "prompt", "runtime", "server")


# ── helpers ────────────────────────────────────────────────────────────────


def list_configs(category: str) -> List[str]:
    """Return sorted list of config names available in *category*."""
    cat_dir = CONFIGS_DIR / category
    if not cat_dir.is_dir():
        return []
    return sorted(p.stem for p in cat_dir.glob("*.yaml"))


def load_yaml(category: str, name: str) -> Dict[str, Any]:
    """Load a single YAML file from ``configs/<category>/<name>.yaml``."""
    path = CONFIGS_DIR / category / f"{name}.yaml"
    if not path.exists():
        available = list_configs(category)
        raise FileNotFoundError(
            f"Config '{name}' not found in configs/{category}/. "
            f"Available: {available}"
        )
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


# ── per-category loaders ──────────────────────────────────────────────────


def load_dataset_config(name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load a dataset config, separating dataset-level model overrides.

    Returns ``(dataset_fields, model_overrides)``.
    Dataset configs may contain a nested ``model:`` key with settings
    (e.g. ``max_tokens``) that should override the base model config for
    that particular dataset.
    """
    cfg = load_yaml("dataset", name)
    model_overrides = cfg.pop("model", {}) or {}
    # Ensure optional fields exist so callers don't have to guard
    cfg.setdefault("solution_col", None)
    cfg.setdefault("hf_config", None)
    return cfg, model_overrides


def load_model_config(name: str) -> Dict[str, Any]:
    """Load a model config (name, dtype, sampling params, …)."""
    return load_yaml("model", name)


def load_prompt_config(name: str) -> Dict[str, Any]:
    """Load a prompt config (template string, …)."""
    return load_yaml("prompt", name)


def load_runtime_config(name: str) -> Dict[str, Any]:
    """Load runtime settings (output_dir, seed, limit, …)."""
    return load_yaml("runtime", name)


def load_server_config(name: str) -> Dict[str, Any]:
    """Load server / API settings (base_url, api_key, …)."""
    return load_yaml("server", name)


# ── composite loader ──────────────────────────────────────────────────────


def load_full_config(
    dataset: str,
    model: str = "qwen2_5_math_1_5b",
    prompt: str = "qwen_math",
    runtime: str = "default",
    server: str = "vllm_local",
) -> Dict[str, Any]:
    """Load and merge all config sections into a single dict.

    Dataset-level model overrides (e.g. ``max_tokens`` per dataset)
    are merged into the ``model`` section.
    """
    ds_cfg, ds_model_overrides = load_dataset_config(dataset)
    model_cfg = load_model_config(model)
    prompt_cfg = load_prompt_config(prompt)
    runtime_cfg = load_runtime_config(runtime)
    server_cfg = load_server_config(server)

    # Dataset-level overrides take precedence over base model config
    if ds_model_overrides:
        model_cfg.update(ds_model_overrides)

    return {
        "dataset": ds_cfg,
        "model": model_cfg,
        "prompt": prompt_cfg,
        "runtime": runtime_cfg,
        "server": server_cfg,
    }
