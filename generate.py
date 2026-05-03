"""
Генерация ответов с сохранением всех метаданных для последующей оценки.

Сид берётся из CLI/runtime-конфига.
Всегда собирает карты внимания (нужны для эстиматора AttentionScore).

Пример использования:
    python generate.py --dataset gsm8k --model-config qwen2_5_math_7b \\
        --output results/gsm8k_7b.json

Сохранённые данные затем передаются в evaluate.py:
    python evaluate.py --generations results/gsm8k_7b.json
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.answer_utils import extract_boxed_content, parse_gold_answer
from src.config_loader import (
    list_configs,
    load_dataset_config,
    load_model_config,
    load_prompt_config,
    load_runtime_config,
)
from src.dataset_selection import apply_dataset_selection
from src.generation import generate_batch, resolve_dtype
from src.reproducibility import DEFAULT_SEED, configure_reproducibility, resolve_seed


def _is_oom(exc: BaseException) -> bool:
    """True если исключение является CUDA Out-of-Memory."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


# ── воспроизводимость ───────────────────────────────────────────────────────


# ── сохранение результатов ──────────────────────────────────────────────────

def _attn_path(output: str) -> Path:
    return Path(output).with_suffix(".attn.npz")


def save_generations(
    path: str,
    *,
    model_name: str,
    dataset: str,
    preds: List[str],
    golds: List[str],
    raw_texts: List[str],
    log_likelihoods: List[List[float]],
    all_prompts: List[str],
    all_greedy_tokens: List[Optional[List[int]]],
    all_attention: List[Optional[np.ndarray]],
    seed: int,
    source_indices: List[int],
    dataset_selection: Dict[str, Any],
) -> None:
    """Сохраняет данные генерации в JSON (+ .attn.npz для карт внимания)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "version": 2,
        "metadata": {
            "model_name": model_name,
            "dataset": dataset,
            "seed": seed,
            "deterministic_algorithms": True,
            "attention_format": "diag_generated_block",
            "dataset_selection": dataset_selection,
        },
        "preds": preds,
        "golds": golds,
        "raw_texts": raw_texts,
        "log_likelihoods": log_likelihoods,
        "all_prompts": all_prompts,
        "all_greedy_tokens": all_greedy_tokens,
        "source_indices": source_indices,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logging.info("Генерации сохранены: %s", path)

    # Numpy-массивы attention сохраняем отдельно — они могут быть большими.
    has_attention = any(x is not None for x in all_attention)
    if has_attention:
        attn_path = _attn_path(path)
        valid_indices = [i for i, x in enumerate(all_attention) if x is not None]
        np.savez_compressed(
            str(attn_path),
            **{str(i): all_attention[i] for i in valid_indices},
            _index=np.array(valid_indices, dtype=np.int64),
            _total=np.array([len(all_attention)], dtype=np.int64),
            _format=np.array(["diag_generated_block"]),
        )
        logging.info("Карты внимания сохранены: %s", attn_path)
    else:
        logging.warning("Карты внимания не собраны; AttentionScore будет недоступен.")


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    available_datasets = list_configs("dataset")
    available_models = list_configs("model")
    available_prompts = list_configs("prompt")
    available_runtimes = list_configs("runtime")

    p = argparse.ArgumentParser(
        description=(
            "Генерирует ответы модели и сохраняет все метаданные "
            "(preds, golds, log_likelihoods, attention) для последующей оценки. "
            "Сид берётся из --seed или runtime-конфига."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # -- конфиги --
    p.add_argument("--dataset", required=True, choices=available_datasets,
                   help="Конфиг датасета (configs/dataset/).")
    p.add_argument("--model-config", default="qwen2_5_math_1_5b", choices=available_models,
                   help="Конфиг модели (configs/model/).")
    p.add_argument("--prompt-config", default="qwen_math", choices=available_prompts,
                   help="Конфиг промпта (configs/prompt/).")
    p.add_argument("--runtime-config", default="default", choices=available_runtimes,
                   help="Конфиг runtime (configs/runtime/).")

    # -- переопределения --
    p.add_argument("--model", default=None, help="Путь / HF-имя модели (переопределяет конфиг).")
    p.add_argument("--dtype", default=None, help="Тип данных: float16 / bfloat16 / float32.")
    p.add_argument("--limit", type=int, default=None, help="Ограничение числа примеров.")
    p.add_argument("--max-tokens", type=int, default=None, help="Максимальное число новых токенов.")
    p.add_argument("--do-sample", action="store_true", default=None, help="Включить сэмплинг.")
    p.add_argument("--temperature", type=float, default=None, help="Температура сэмплинга.")
    p.add_argument("--top-p", type=float, default=None, help="Top-p (nucleus sampling).")
    p.add_argument("--seed", type=int, default=None, help="Сид; по умолчанию из runtime-конфига.")
    p.add_argument("--batch-size", type=int, default=64, help="Размер батча.")
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Уровень логирования.",
    )

    # -- выход --
    p.add_argument(
        "--output", required=True, metavar="FILE",
        help="Путь к JSON-файлу для сохранения результатов (напр. results/gsm8k_7b.json).",
    )

    return p.parse_args()


# ── основная функция ─────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── настройка логирования: консоль — INFO+, файл — DEBUG+ ────────────────
    log_fmt_console = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(message)s", datefmt="%H:%M:%S"
    )
    log_fmt_file = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(getattr(logging, args.log_level))
    console_handler.setFormatter(log_fmt_console)

    log_file = Path(args.output).with_suffix(".log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(log_fmt_file)

    logging.root.setLevel(logging.DEBUG)  # root перехватывает всё, раздают хендлеры
    logging.root.addHandler(console_handler)
    logging.root.addHandler(file_handler)
    logging.info("Лог записывается в %s", log_file)

    # -- конфиги --
    ds_cfg, ds_model_overrides = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model_config)
    prompt_cfg = load_prompt_config(args.prompt_config)
    runtime_cfg = load_runtime_config(args.runtime_config)
    model_cfg.update(ds_model_overrides)

    seed = resolve_seed(args.seed, runtime_cfg.get("seed"), default=DEFAULT_SEED)
    configure_reproducibility(seed)
    logging.info("Сид зафиксирован: %d. deterministic_algorithms=True", seed)

    model_name  = args.model       or model_cfg["name"]
    dtype       = args.dtype       or model_cfg.get("dtype", "float16")
    max_tokens  = args.max_tokens  or int(model_cfg.get("max_tokens", 512))
    do_sample   = args.do_sample   if args.do_sample is not None else bool(model_cfg.get("do_sample", False))
    temperature = args.temperature if args.temperature is not None else float(model_cfg.get("temperature", 0.6))
    top_p       = args.top_p       if args.top_p is not None else float(model_cfg.get("top_p", 0.95))
    limit       = args.limit       if args.limit is not None else runtime_cfg.get("limit")
    prompt_template = prompt_cfg["template"]

    # -- загрузка датасета --
    t0 = time.perf_counter()
    ds = load_dataset(ds_cfg["hf_path"], ds_cfg.get("hf_config"), split=ds_cfg["split"])
    ds, source_indices, dataset_selection = apply_dataset_selection(
        ds,
        ds_cfg,
        runtime_limit=limit,
        seed=seed,
    )
    logging.info(
        "Датасет загружен (%d/%d примеров): %.2fs",
        len(ds),
        dataset_selection["original_size"],
        time.perf_counter() - t0,
    )
    logging.info(
        "Выборка датасета: type=%s, seed=%d, сохранено индексов=%d",
        dataset_selection["type"],
        seed,
        len(source_indices),
    )

    all_prompts: List[str] = []
    all_golds: List[str] = []
    for row in ds:
        question = str(row.get(ds_cfg["question_col"], "") or "")
        input = str(row.get(ds_cfg["input_col"], "") or "") if ds_cfg.get("input_col") else ""
        if prompt_template.find("{input}") >= 0:
            prompt = prompt_template.format(question=question, input=input)
        else:
            prompt = prompt_template.format(question=question)
        all_prompts.append(prompt)
        all_golds.append(parse_gold_answer(ds_cfg, row))

    # -- загрузка модели --    t0 = time.perf_counter()
    logging.info("Загрузка модели %s ...", model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        torch_dtype=resolve_dtype(dtype),
        device_map="auto",
    )

    quantization = model_cfg.get("quantization")
    if quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=resolve_dtype(dtype),
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        logging.info("Квантизация: 4-bit (NF4).")
    elif quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        logging.info("Квантизация: 8-bit.")

    # Карты внимания требуют eager attention и отключения sliding window.
    attn_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    attn_config.sliding_window = None
    load_kwargs["config"] = attn_config
    if bool(model_cfg.get("enforce_eager", False)):
        load_kwargs["attn_implementation"] = "eager"
    # Eager attention нестабилен с float16 -> переключаем на bfloat16.
    if bool(model_cfg.get("enforce_eager", False)) and load_kwargs["torch_dtype"] == torch.float16:
        load_kwargs["torch_dtype"] = torch.bfloat16
        logging.info("Переключение на bfloat16 для надёжного сбора attention.")

    if not bool(model_cfg.get("enforce_eager", False)):
        load_kwargs.pop("attn_implementation", None)
        load_kwargs["torch_dtype"] = resolve_dtype(dtype)
        logging.info("Using the model default attention backend for generation.")

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    logging.info("Модель загружена: %.2fs", time.perf_counter() - t0)

    # -- генерация с автоопределением размера батча по VRAM --
    PROBE_BATCH_SIZE = 16      # размер пробного батча
    TARGET_FILL      = 0.75   # целевая загрузка VRAM
    OOM_STEP         = 50      # процент уменьшения батча при OOM

    preds: List[str] = []
    raw_texts: List[str] = []
    golds: List[str] = []
    log_likelihoods: List[List[float]] = []
    all_greedy_tokens: List[Optional[List[int]]] = []
    all_attention: List[Optional[np.ndarray]] = []

    n_total = len(all_prompts)
    t_gen_start = time.perf_counter()
    pbar = tqdm(total=n_total, desc=f"Генерация ({args.dataset})")
    global_batch_idx = 0

    # ── 1. VRAM после загрузки модели (per-GPU) ───────────────────────────
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus > 0:
        baseline_per_gpu = [torch.cuda.memory_allocated(i) for i in range(n_gpus)]
        total_per_gpu    = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
        torch.cuda.reset_peak_memory_stats()
        for i in range(n_gpus):
            logging.info(
                "VRAM GPU %d: %.2f GB занято / %.2f GB (%.1f%%)",
                i,
                baseline_per_gpu[i] / 1e9,
                total_per_gpu[i] / 1e9,
                100.0 * baseline_per_gpu[i] / total_per_gpu[i],
            )
    else:
        baseline_per_gpu = []
        total_per_gpu    = []

    # ── 2. Пробный батч ───────────────────────────────────────────────────
    current_probe_size = min(PROBE_BATCH_SIZE, n_total, max(1, args.batch_size))
    logging.info("AUTO-BS: пробный батч (%d примеров)...", current_probe_size)
    probe_results = None
    while current_probe_size >= 1:
        try:
            probe_results = generate_batch(
                model, tokenizer, all_prompts[:current_probe_size], max_tokens,
                do_sample, temperature, top_p,
                collect_attention=True,
            )
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            new_ps = max(1, current_probe_size - max(1, current_probe_size * OOM_STEP // 100))
            torch.cuda.empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if new_ps == current_probe_size:  # уже 1, уменьшить нельзя
                raise RuntimeError(
                    "CUDA OOM даже при probe_size=1. Недостаточно памяти GPU."
                ) from exc
            logging.warning("OOM: пробный батч %d -> %d", current_probe_size, new_ps)
            current_probe_size = new_ps
    assert probe_results is not None  # гарантируется циклом выше
    global_batch_idx += 1

    # ── 3–4. Вычисляем оптимальный размер батча (per-GPU, bottleneck) ────
    if n_gpus > 0:
        peak_per_gpu  = [torch.cuda.max_memory_allocated(i) for i in range(n_gpus)]
        delta_per_gpu = [peak_per_gpu[i] - baseline_per_gpu[i] for i in range(n_gpus)]

        # На каждом GPU: сколько батчей такого же размера поместится до TARGET_FILL
        max_bs_per_gpu: List[int] = []
        for i in range(n_gpus):
            delta = delta_per_gpu[i]
            if delta <= 0:
                max_bs_per_gpu.append(10 ** 6)  # этот GPU не участвует — не ограничиваем
                continue
            allowed = max(total_per_gpu[i] * TARGET_FILL - baseline_per_gpu[i], 0.0)
            max_bs_per_gpu.append(max(1, int(allowed / delta * current_probe_size)))
            logging.info(
                "AUTO-BS GPU %d: delta=%.0f MB для %d примеров -> %.1f MB/пример, "
                "свободно %.2f GB, max_bs=%d",
                i,
                delta / 1e6,
                current_probe_size,
                delta / current_probe_size / 1e6,
                (total_per_gpu[i] - baseline_per_gpu[i]) / 1e9,
                max_bs_per_gpu[-1],
            )

        auto_batch_size = min(max_bs_per_gpu)  # ограничивающий GPU
        current_batch_size = min(auto_batch_size, max(1, args.batch_size))
        bottleneck = max_bs_per_gpu.index(auto_batch_size)
        logging.info(
            "AUTO-BS: оптимальный bs=%d (≈%.0f%% VRAM, ограничивающий GPU %d)",
            current_batch_size, TARGET_FILL * 100, bottleneck,
        )
        if current_batch_size < auto_batch_size:
            logging.info("AUTO-BS: capped by --batch-size=%d.", args.batch_size)
    else:
        current_batch_size = args.batch_size
        logging.warning("AUTO-BS: CUDA недоступна, используем --batch-size=%d.", current_batch_size)

    # Сохраняем результаты пробного батча
    for j, br in enumerate(probe_results):
        pred = extract_boxed_content(br.text) or ""
        preds.append(pred)
        raw_texts.append(br.text)
        golds.append(all_golds[j])
        log_likelihoods.append(br.log_probs)
        all_greedy_tokens.append(br.token_ids)
        all_attention.append(br.attention)
    pbar.update(current_probe_size)
    offset = current_probe_size

    # ── 5. Основной цикл генерации ────────────────────────────────────────
    while offset < n_total:
        end = min(offset + current_batch_size, n_total)
        batch_prompts = all_prompts[offset:end]

        try:
            t_batch = time.perf_counter()
            batch_results = generate_batch(
                model, tokenizer, batch_prompts, max_tokens,
                do_sample, temperature, top_p,
                collect_attention=True,
            )
            elapsed = time.perf_counter() - t_batch
            global_batch_idx += 1
            logging.info(
                "Батч %d (bs=%d): %.2fs (%d примеров, %.2fs/пример)",
                global_batch_idx, current_batch_size, elapsed,
                len(batch_prompts), elapsed / len(batch_prompts),
            )

        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            # cudaErrorLaunchFailure («not a recoverable OOM») — CUDA-контекст
            # невосстановим, перезапуск процесса вне. Ретрай невозможен.
            if "launch failure" in str(exc).lower() or "unspecified" in str(exc).lower():
                raise RuntimeError(
                    "CUDA контекст сломан после OOM (cudaErrorLaunchFailure). "
                    "Требуется перезапуск процесса."
                ) from exc
            new_bs = max(1, current_batch_size - max(1, current_batch_size * OOM_STEP // 100))
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass  # CUDA контекст может быть поврёждён после OOM
            gc.collect()
            if new_bs == current_batch_size:
                raise RuntimeError(
                    "CUDA OOM даже при batch_size=1. "
                    "Недостаточно памяти GPU для генерации."
                ) from exc
            logging.warning("OOM: batch_size=%d → %d (offset=%d)", current_batch_size, new_bs, offset)
            current_batch_size = new_bs
            continue

        for j, br in enumerate(batch_results):
            pred = extract_boxed_content(br.text) or ""
            preds.append(pred)
            raw_texts.append(br.text)
            golds.append(all_golds[offset + j])
            log_likelihoods.append(br.log_probs)
            all_greedy_tokens.append(br.token_ids)
            all_attention.append(br.attention)

        pbar.update(len(batch_results))
        offset = end

    pbar.close()

    t_gen_total = time.perf_counter() - t_gen_start
    logging.info("Генерация завершена: %.2fs", t_gen_total)

    # Оперативная фиксация точности.
    n_correct = sum(1 for p, g in zip(preds, golds) if p.strip() == g.strip())
    logging.info(
        "Примеров: %d, правильно (exact match): %d (%.1f%%)",
        len(preds), n_correct, 100.0 * n_correct / max(len(preds), 1),
    )

    # -- сохранение --
    save_generations(
        args.output,
        model_name=model_name,
        dataset=args.dataset,
        preds=preds,
        golds=golds,
        raw_texts=raw_texts,
        log_likelihoods=log_likelihoods,
        all_prompts=all_prompts,
        all_greedy_tokens=all_greedy_tokens,
        all_attention=all_attention,
        seed=seed,
        source_indices=source_indices,
        dataset_selection=dataset_selection,
    )


if __name__ == "__main__":
    main()
