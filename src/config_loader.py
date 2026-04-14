"""
Единый загрузчик конфигураций YAML для экспериментального рабочего пространства.

Загружает конфиги из директории ``configs/``, организованной по категориям:

  configs/dataset/   — определения датасетов (путь HF, столбцы и т.д.)
  configs/model/     — параметры модели (имя, dtype, параметры сэмплинга)
  configs/prompt/    — шаблоны промптов
  configs/runtime/   — параметры запуска (выходная директория, seed, лимит)
  configs/server/    — настройки сервера / API

Пример использования::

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


# -- вспомогательные функции ------------------------------------------------


def list_configs(category: str) -> List[str]:
    """Возвращает отсортированный список доступных конфигураций в *category*."""
    cat_dir = CONFIGS_DIR / category
    if not cat_dir.is_dir():
        return []
    return sorted(p.stem for p in cat_dir.glob("*.yaml"))


def load_yaml(category: str, name: str) -> Dict[str, Any]:
    """Загружает один YAML-файл из ``configs/<category>/<name>.yaml``."""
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


# -- per-category loaders --------------------------------------------------


def load_dataset_config(name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Загружает конфигурацию датасета, выделяя переопределения параметров модели.

    Возвращает ``(поля_датасета, переопределения_модели)``.
    Конфиги датасетов могут содержать вложенный ключ ``model:`` с настройками
    (например, ``max_tokens``), которые переопределяют базовую конфигурацию
    модели для данного датасета.
    """
    cfg = load_yaml("dataset", name)
    model_overrides = cfg.pop("model", {}) or {}
    # Гарантируем наличие необязательных полей, чтобы не проверять их в вызывающем коде
    cfg.setdefault("input_col", None)
    cfg.setdefault("solution_col", None)
    cfg.setdefault("hf_config", None)
    if not cfg.get("gold_col") and cfg.get("answer_col"):
        cfg["gold_col"] = cfg["answer_col"]
    cfg.setdefault("gold_parser", "identity")
    return cfg, model_overrides


def load_model_config(name: str) -> Dict[str, Any]:
    """Загружает конфигурацию модели (имя, dtype, параметры сэмплинга и т.д.)."""
    return load_yaml("model", name)


def load_prompt_config(name: str) -> Dict[str, Any]:
    """Загружает конфигурацию промпта (строка шаблона и т.д.)."""
    return load_yaml("prompt", name)


def load_runtime_config(name: str) -> Dict[str, Any]:
    """Загружает параметры запуска (output_dir, seed, limit и т.д.)."""
    return load_yaml("runtime", name)


def load_server_config(name: str) -> Dict[str, Any]:
    """Загружает настройки сервера / API (base_url, api_key и т.д.)."""
    return load_yaml("server", name)


# -- composite loader ------------------------------------------------------


def load_full_config(
    dataset: str,
    model: str = "qwen2_5_math_1_5b",
    prompt: str = "qwen_math",
    runtime: str = "default",
    server: str = "vllm_local",
) -> Dict[str, Any]:
    """Загружает и объединяет все разделы конфигурации в один словарь.

    Переопределения модели на уровне датасета (например, ``max_tokens`` для
    конкретного датасета) объединяются в раздел ``model``.
    """
    ds_cfg, ds_model_overrides = load_dataset_config(dataset)
    model_cfg = load_model_config(model)
    prompt_cfg = load_prompt_config(prompt)
    runtime_cfg = load_runtime_config(runtime)
    server_cfg = load_server_config(server)

    # Переопределения на уровне датасета имеют приоритет над базовой конфигурацией модели
    if ds_model_overrides:
        model_cfg.update(ds_model_overrides)

    return {
        "dataset": ds_cfg,
        "model": model_cfg,
        "prompt": prompt_cfg,
        "runtime": runtime_cfg,
        "server": server_cfg,
    }
