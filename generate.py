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
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import argparse
import gc
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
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
from src.dataset_loading import load_configured_dataset
from src.dataset_selection import apply_dataset_selection
from src.input_snapshot import write_input_snapshot
from src.generation import BatchResult, attach_attention_maps, generate_batch, resolve_dtype
from src.reproducibility import DEFAULT_SEED, configure_reproducibility, resolve_seed


def _write_progress(progress_file: Optional[str], progress: float, message: str) -> None:
    """Записывает progress/message в JSON-файл для UI платформы. Best-effort, no-op если path не задан."""
    if not progress_file:
        return
    try:
        payload = {"progress": round(max(0.0, min(100.0, progress)), 2), "message": str(message)[:500]}
        Path(progress_file).write_text(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


def _is_oom(exc: BaseException) -> bool:
    """True если исключение является CUDA Out-of-Memory."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


_BITSANDBYTES_8BIT_PREFILL_ROW_LIMIT = 60_000


def _is_bnb_8bit_cuda_config_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "invalid configuration argument" in message and "ops.cu" in message


def _resolve_transformers_load_dtype(dtype: str, model_cfg: Dict[str, Any]) -> torch.dtype:
    requested_dtype = resolve_dtype(dtype)
    quantization = model_cfg.get("quantization")
    if (
        bool(model_cfg.get("enforce_eager", False))
        and requested_dtype == torch.float16
        and quantization != "8bit"
    ):
        return torch.bfloat16
    return requested_dtype


def _transformers_prefill_batch_size(
    model_cfg: Dict[str, Any],
    requested_batch_size: int,
    max_prompt_tokens: int,
) -> int:
    requested_batch_size = max(1, int(requested_batch_size))
    if model_cfg.get("quantization") != "8bit":
        return requested_batch_size

    row_limit = int(model_cfg.get("transformers_prefill_row_limit", _BITSANDBYTES_8BIT_PREFILL_ROW_LIMIT))
    if row_limit <= 0:
        return requested_batch_size

    max_prompt_tokens = max(1, int(max_prompt_tokens))
    return max(1, min(requested_batch_size, row_limit // max_prompt_tokens))


def _format_prompts_for_generation(tokenizer: Any, prompts: List[str]) -> List[str]:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
    return prompts


def _format_and_tokenize_prompts(
    tokenizer: Any,
    prompts: List[str],
    chunk_size: int = 1024,
) -> Tuple[List[str], List[List[int]]]:
    formatted_prompts: List[str] = []
    prompt_token_ids: List[List[int]] = []
    for start in range(0, len(prompts), chunk_size):
        chunk = prompts[start:start + chunk_size]
        formatted = _format_prompts_for_generation(tokenizer, chunk)
        formatted_prompts.extend(formatted)
        encoded = tokenizer(formatted, padding=False, truncation=False)
        prompt_token_ids.extend([list(ids) for ids in encoded["input_ids"]])
    return formatted_prompts, prompt_token_ids


def _prompt_token_lengths(tokenizer: Any, prompts: List[str], chunk_size: int = 1024) -> List[int]:
    _, prompt_token_ids = _format_and_tokenize_prompts(tokenizer, prompts, chunk_size=chunk_size)
    return [len(ids) for ids in prompt_token_ids]


def _visible_gpu_count(default: int = 1) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return default
    devices = [item.strip() for item in visible.split(",") if item.strip() and item.strip() != "-1"]
    return max(len(devices), default)


def _clean_generated_token_ids(token_ids: Any, tokenizer: Any) -> List[int]:
    ids = [int(token_id) for token_id in (token_ids or [])]
    trailing_special = {tokenizer.pad_token_id, tokenizer.eos_token_id}
    trailing_special.discard(None)
    while ids and ids[-1] in trailing_special:
        ids.pop()
    return ids


def _vllm_quantization_kwargs(model_cfg: Dict[str, Any], dtype: str) -> Dict[str, Any]:
    quantization = str(model_cfg.get("quantization") or "").lower()
    if quantization == "4bit":
        return {
            "quantization": "bitsandbytes",
            "load_format": "bitsandbytes",
        }
    if quantization == "8bit":
        raise ValueError(
            "vLLM decode for bitsandbytes 8-bit base HF checkpoints is disabled: "
            "it would make generation and scoring use different model precisions. "
            "Use --generation-backend transformers for honest 8-bit metrics."
        )
    return {}


def _resolve_generation_backend(requested: str, model_cfg: Dict[str, Any]) -> str:
    requested = (requested or "auto").lower()
    quantization = str(model_cfg.get("quantization") or "").lower()
    if requested == "auto":
        if quantization == "8bit":
            return "transformers"
        return "vllm"
    if requested == "vllm" and quantization == "8bit":
        raise ValueError(
            "--generation-backend vllm is not allowed for quantization=8bit because metrics would be hybrid. "
            "Use --generation-backend auto/transformers for 8-bit models."
        )
    return requested


def _load_transformers_model(model_name: str, model_cfg: Dict[str, Any], dtype: str, *, purpose: str) -> Any:
    logging.info("Загрузка Transformers-модели для %s: %s ...", purpose, model_name)
    t0 = time.perf_counter()
    load_dtype = _resolve_transformers_load_dtype(dtype, model_cfg)
    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        torch_dtype=load_dtype,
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
        logging.info("Transformers %s quantization: 4-bit (NF4).", purpose)
    elif quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        logging.info("Transformers %s quantization: 8-bit.", purpose)

    attn_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    attn_config.sliding_window = None
    load_kwargs["config"] = attn_config
    if bool(model_cfg.get("enforce_eager", False)):
        load_kwargs["attn_implementation"] = "eager"
    if load_dtype == torch.bfloat16:
        logging.info("Переключение на bfloat16 для надёжного сбора attention.")
    elif quantization == "8bit" and bool(model_cfg.get("enforce_eager", False)) and load_dtype == torch.float16:
        logging.info("8-bit bitsandbytes: сохраняем float16 activations вместо bfloat16.")
    if not bool(model_cfg.get("enforce_eager", False)):
        load_kwargs.pop("attn_implementation", None)
        load_kwargs["torch_dtype"] = resolve_dtype(dtype)
        logging.info("Using the model default attention backend for %s.", purpose)

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    logging.info("Transformers-модель для %s загружена: %.2fs", purpose, time.perf_counter() - t0)
    return model


def _cleanup_vllm() -> None:
    try:
        from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception as exc:
        logging.debug("vLLM cleanup skipped/failed: %s", exc)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_with_vllm(
    *,
    model_name: str,
    model_cfg: Dict[str, Any],
    tokenizer: Any,
    formatted_prompts: List[str],
    sorted_indices: List[int],
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    dtype: str,
    seed: int,
    request_batch_size: int,
    vllm_tensor_parallel_size: Optional[int],
    vllm_gpu_memory_utilization: Optional[float],
    vllm_max_model_len: Optional[int],
    progress_file: Optional[str] = None,
) -> List[BatchResult]:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required for the two-phase generation path. "
            "Install `vllm` or use an environment that includes it."
        ) from exc

    tensor_parallel_size = (
        vllm_tensor_parallel_size
        or int(model_cfg.get("tensor_parallel_size") or _visible_gpu_count(default=1))
    )
    gpu_memory_utilization = (
        float(vllm_gpu_memory_utilization)
        if vllm_gpu_memory_utilization is not None
        else float(model_cfg.get("gpu_memory_utilization", 0.90))
    )

    llm_kwargs: Dict[str, Any] = {
        "model": model_name,
        "trust_remote_code": True,
        "dtype": dtype if dtype in {"auto", "float16", "bfloat16", "float32"} else "auto",
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "seed": seed,
    }
    max_model_len = vllm_max_model_len or model_cfg.get("vllm_max_model_len")
    if max_model_len:
        llm_kwargs["max_model_len"] = int(max_model_len)
    if model_cfg.get("limit_mm_per_prompt") is not None:
        llm_kwargs["limit_mm_per_prompt"] = dict(model_cfg["limit_mm_per_prompt"])
    llm_kwargs.update(_vllm_quantization_kwargs(model_cfg, dtype))

    logging.info(
        "PHASE 1/2: vLLM generation: model=%s, tp=%d, max_tokens=%d, request_batch_size=%d",
        model_name,
        tensor_parallel_size,
        max_tokens,
        request_batch_size,
    )
    if llm_kwargs.get("quantization") == "bitsandbytes":
        logging.info("vLLM quantization: bitsandbytes (%s).", model_cfg.get("quantization"))

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=temperature if do_sample else 0.0,
        top_p=top_p if do_sample else 1.0,
        max_tokens=max_tokens,
        seed=seed,
    )

    results: List[BatchResult] = [BatchResult(text="", log_probs=[], token_ids=[]) for _ in formatted_prompts]
    pbar = tqdm(total=len(formatted_prompts), desc="vLLM generation")
    global_batch_idx = 0
    total_batches = max(1, (len(sorted_indices) + request_batch_size - 1) // request_batch_size)
    try:
        for start in range(0, len(sorted_indices), request_batch_size):
            end = min(start + request_batch_size, len(sorted_indices))
            batch_indices = sorted_indices[start:end]
            batch_prompts = [formatted_prompts[i] for i in batch_indices]

            t_batch = time.perf_counter()
            outputs = llm.generate(batch_prompts, sampling_params, use_tqdm=True)
            elapsed = time.perf_counter() - t_batch
            global_batch_idx += 1

            for original_idx, request_output in zip(batch_indices, outputs):
                if not getattr(request_output, "outputs", None):
                    results[original_idx] = BatchResult(text="", log_probs=[], token_ids=[])
                    continue
                output = request_output.outputs[0]
                text = str(getattr(output, "text", "") or "")
                token_ids = _clean_generated_token_ids(getattr(output, "token_ids", []), tokenizer)
                if not token_ids and text:
                    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                results[original_idx] = BatchResult(text=text, log_probs=[], token_ids=token_ids)

            logging.info(
                "vLLM batch %d (requests=%d): %.2fs (%.2fs/example)",
                global_batch_idx,
                len(batch_prompts),
                elapsed,
                elapsed / max(len(batch_prompts), 1),
            )
            pbar.update(len(batch_prompts))
            _write_progress(progress_file, 10.0 + 45.0 * (pbar.n / max(pbar.total, 1)),
                            f"Generating: batch {global_batch_idx}/{total_batches}")
    finally:
        pbar.close()
        del llm
        _cleanup_vllm()

    return results


def _generate_with_transformers(
    *,
    model_name: str,
    model_cfg: Dict[str, Any],
    tokenizer: Any,
    prompts: List[str],
    sorted_indices: List[int],
    prompt_lengths: List[int],
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    dtype: str,
    seed: int,
    batch_size: int,
    progress_file: Optional[str] = None,
) -> List[BatchResult]:
    configure_reproducibility(seed)
    logging.info("Transformers seed/determinism configured: %d. deterministic_algorithms=True", seed)
    model = _load_transformers_model(model_name, model_cfg, dtype, purpose="generation+attention")

    results: List[BatchResult] = [BatchResult(text="", log_probs=[], token_ids=None) for _ in prompts]
    pbar = tqdm(total=len(prompts), desc="Transformers generation")
    current_batch_size = max(1, batch_size)
    offset = 0
    global_batch_idx = 0
    try:
        while offset < len(sorted_indices):
            max_prompt_tokens = prompt_lengths[sorted_indices[offset]] if sorted_indices else 1
            effective_batch_size = _transformers_prefill_batch_size(
                model_cfg,
                current_batch_size,
                max_prompt_tokens,
            )
            if effective_batch_size < current_batch_size:
                logging.info(
                    "8-bit Transformers prefill batch cap: requested=%d effective=%d max_prompt_tokens=%d",
                    current_batch_size,
                    effective_batch_size,
                    max_prompt_tokens,
                )
            end = min(offset + effective_batch_size, len(sorted_indices))
            batch_indices = sorted_indices[offset:end]
            batch_prompts = [prompts[i] for i in batch_indices]
            batch_lens = [prompt_lengths[i] for i in batch_indices]

            try:
                t_batch = time.perf_counter()
                batch_results = generate_batch(
                    model,
                    tokenizer,
                    batch_prompts,
                    max_tokens,
                    do_sample,
                    temperature,
                    top_p,
                    collect_attention=True,
                )
                elapsed = time.perf_counter() - t_batch
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                is_bnb_config_error = _is_bnb_8bit_cuda_config_error(exc)
                if not _is_oom(exc) and not is_bnb_config_error:
                    raise
                if "launch failure" in str(exc).lower() or "unspecified" in str(exc).lower():
                    raise RuntimeError(
                        "CUDA контекст сломан после OOM (cudaErrorLaunchFailure). "
                        "Требуется перезапуск процесса."
                    ) from exc
                failed_batch_size = max(1, len(batch_indices))
                new_bs = max(1, failed_batch_size - max(1, failed_batch_size * 25 // 100))
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                gc.collect()
                if new_bs >= failed_batch_size:
                    raise RuntimeError(
                        "CUDA/bitsandbytes ошибка даже при batch_size=1. "
                        "Требуется перезапуск процесса или отключение 8-bit Transformers backend."
                    ) from exc
                logging.warning(
                    "%s: Transformers batch_size=%d -> %d (offset=%d, prompt_tokens=%d-%d)",
                    "bitsandbytes CUDA config error" if is_bnb_config_error else "OOM",
                    failed_batch_size,
                    new_bs,
                    offset,
                    min(batch_lens) if batch_lens else 0,
                    max(batch_lens) if batch_lens else 0,
                )
                current_batch_size = min(current_batch_size, new_bs)
                continue

            if len(batch_results) != len(batch_indices):
                raise RuntimeError(
                    f"generate_batch returned {len(batch_results)} results for {len(batch_indices)} prompts."
                )
            for original_idx, br in zip(batch_indices, batch_results):
                results[original_idx] = br

            global_batch_idx += 1
            logging.info(
                "Transformers batch %d (bs=%d, prompt_tokens=%d-%d): %.2fs (%.2fs/example)",
                global_batch_idx,
                len(batch_indices),
                min(batch_lens) if batch_lens else 0,
                max(batch_lens) if batch_lens else 0,
                elapsed,
                elapsed / max(len(batch_indices), 1),
            )
            pbar.update(len(batch_results))
            _write_progress(progress_file, 10.0 + 45.0 * (pbar.n / max(pbar.total, 1)),
                            f"Transformers gen: batch {global_batch_idx}")
            offset = end
    finally:
        pbar.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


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
        attention_arrays: Dict[str, np.ndarray] = {}
        for i in valid_indices:
            attention = all_attention[i]
            if attention is not None:
                attention_arrays[str(i)] = attention
        archive_payload: Dict[str, Any] = dict(attention_arrays)
        archive_payload.update(
            _index=np.array(valid_indices, dtype=np.int64),
            _total=np.array([len(all_attention)], dtype=np.int64),
            _format=np.array(["diag_generated_block"]),
        )
        np.savez_compressed(
            str(attn_path),
            **archive_payload,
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
    p.add_argument(
        "--generation-backend",
        choices=["auto", "vllm", "transformers"],
        default="auto",
        help="Backend генерации: auto использует Transformers для 8-bit и vLLM для остальных.",
    )
    p.add_argument("--batch-size", type=int, default=256, help="Размер чанка запросов vLLM / scoring.")
    p.add_argument(
        "--vllm-tensor-parallel-size",
        type=int,
        default=None,
        help="Tensor parallel size для vLLM; по умолчанию из model config или CUDA_VISIBLE_DEVICES.",
    )
    p.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=None,
        help="Доля VRAM для vLLM KV-cache; по умолчанию из model config.",
    )
    p.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=None,
        help="Опциональный max_model_len для vLLM.",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Уровень логирования.",
    )
    p.add_argument(
        "--progress-file", default=None, metavar="FILE",
        help="Опц. путь к JSON-файлу для записи прогресса (для UI платформы).",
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

    from service.platform_logging import configure, _PlatformLogFormatter

    configure(level=getattr(logging, args.log_level))

    log_file = Path(args.output).with_suffix(".log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_PlatformLogFormatter())
    logging.root.addHandler(file_handler)
    logging.root.setLevel(logging.DEBUG)
    logging.info("log_file", extra={"attributes": {"path": str(log_file)}})

    _write_progress(args.progress_file, 5.0, f"Starting generation: {args.dataset} / {args.model_config}")

    # -- конфиги --
    ds_cfg, ds_model_overrides = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model_config)
    prompt_cfg = load_prompt_config(args.prompt_config)
    runtime_cfg = load_runtime_config(args.runtime_config)
    model_cfg.update(ds_model_overrides)

    seed = resolve_seed(args.seed, runtime_cfg.get("seed"), default=DEFAULT_SEED)
    logging.info(
        "Сид зафиксирован: %d. vLLM multiprocessing=%s; CUDA deterministic setup будет выполнен перед Transformers-фазой.",
        seed,
        os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"),
    )

    model_name  = args.model       or model_cfg["name"]
    dtype       = args.dtype       or model_cfg.get("dtype", "float16")
    max_tokens  = args.max_tokens  or int(model_cfg.get("max_tokens", 512))
    do_sample   = args.do_sample   if args.do_sample is not None else bool(model_cfg.get("do_sample", False))
    temperature = args.temperature if args.temperature is not None else float(model_cfg.get("temperature", 0.6))
    top_p       = args.top_p       if args.top_p is not None else float(model_cfg.get("top_p", 0.95))
    limit       = args.limit       if args.limit is not None else runtime_cfg.get("limit")
    prompt_template = prompt_cfg["template"]
    generation_backend = _resolve_generation_backend(args.generation_backend, model_cfg)
    logging.info(
        "Generation backend: %s (requested=%s, quantization=%s)",
        generation_backend,
        args.generation_backend,
        model_cfg.get("quantization") or "none",
    )

    # -- загрузка датасета --
    t0 = time.perf_counter()
    ds = load_configured_dataset(ds_cfg)
    ds, source_indices, dataset_selection = apply_dataset_selection(
        ds,
        ds_cfg,
        runtime_limit=limit,
        seed=seed,
    )
    logging.info(
        "Датасет загружен (%d/%d примеров, selection=%s, seed=%d): %.2fs",
        len(ds),
        dataset_selection["original_size"],
        dataset_selection["type"],
        seed,
        time.perf_counter() - t0,
    )

    all_prompts: List[str] = []
    all_golds: List[str] = []
    for row in ds:
        row_dict = cast(Dict[str, Any], row)
        question = str(row_dict.get(ds_cfg["question_col"], "") or "")
        input = str(row_dict.get(ds_cfg["input_col"], "") or "") if ds_cfg.get("input_col") else ""
        if prompt_template.find("{input}") >= 0:
            prompt = prompt_template.format(question=question, input=input)
        else:
            prompt = prompt_template.format(question=question)
        all_prompts.append(prompt)
        all_golds.append(parse_gold_answer(ds_cfg, row_dict))

    write_input_snapshot(
        args.output,
        dataset=args.dataset,
        dataset_config=ds_cfg,
        rows=ds,
        prompts=all_prompts,
        golds=all_golds,
        source_indices=source_indices,
        dataset_selection=dataset_selection,
        seed=seed,
        prompt_config=args.prompt_config,
    )

    # -- tokenizer + prompt ids shared by both phases --
    t0 = time.perf_counter()
    logging.info("Загрузка токенизатора %s ...", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    formatted_prompts, prompt_token_ids = _format_and_tokenize_prompts(tokenizer, all_prompts)
    prompt_lengths = [len(ids) for ids in prompt_token_ids]
    sorted_indices = sorted(range(len(all_prompts)), key=lambda i: prompt_lengths[i], reverse=True)
    if prompt_lengths:
        sorted_lengths = sorted(prompt_lengths)
        median_len = sorted_lengths[len(sorted_lengths) // 2]
        logging.info(
            "LENGTH-BUCKET: prompt tokens min/median/max = %d/%d/%d; tokenize+format: %.2fs",
            sorted_lengths[0], median_len, sorted_lengths[-1], time.perf_counter() - t0,
        )

    max_batch_size = max(1, args.batch_size)
    n_total = len(all_prompts)
    golds: List[str] = list(all_golds)

    if generation_backend == "transformers":
        t_gen_start = time.perf_counter()
        generation_results = _generate_with_transformers(
            model_name=model_name,
            model_cfg=model_cfg,
            tokenizer=tokenizer,
            prompts=all_prompts,
            sorted_indices=sorted_indices,
            prompt_lengths=prompt_lengths,
            max_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            dtype=dtype,
            seed=seed,
            batch_size=max_batch_size,
            progress_file=args.progress_file,
        )
        logging.info("Transformers generation+attention завершены: %.2fs", time.perf_counter() - t_gen_start)
        preds: List[str] = [extract_boxed_content(br.text) or "" for br in generation_results]
        raw_texts: List[str] = [br.text for br in generation_results]
        log_likelihoods: List[List[float]] = [br.log_probs for br in generation_results]
        all_greedy_tokens: List[Optional[List[int]]] = [br.token_ids for br in generation_results]
        all_attention: List[Optional[np.ndarray]] = [br.attention for br in generation_results]
    else:
        # -- phase 1: fast autoregressive decoding with vLLM --
        t_gen_start = time.perf_counter()
        generation_results = _generate_with_vllm(
            model_name=model_name,
            model_cfg=model_cfg,
            tokenizer=tokenizer,
            formatted_prompts=formatted_prompts,
            sorted_indices=sorted_indices,
            max_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            dtype=dtype,
            seed=seed,
            request_batch_size=max_batch_size,
            vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            vllm_max_model_len=args.vllm_max_model_len,
            progress_file=args.progress_file,
        )
        logging.info("PHASE 1/2 завершена: %.2fs", time.perf_counter() - t_gen_start)

        preds = [extract_boxed_content(br.text) or "" for br in generation_results]
        raw_texts = [br.text for br in generation_results]
        log_likelihoods = [[] for _ in generation_results]
        all_greedy_tokens = [br.token_ids for br in generation_results]
        all_attention = [None] * n_total

        # -- phase 2: teacher-forced scoring + attention with Transformers --
        configure_reproducibility(seed)
        logging.info("Transformers seed/determinism configured: %d. deterministic_algorithms=True", seed)
        model = _load_transformers_model(model_name, model_cfg, dtype, purpose="scoring/attention")

        score_order = sorted(
            range(n_total),
            key=lambda i: prompt_lengths[i] + len(all_greedy_tokens[i] or []),
            reverse=True,
        )
        t_score_start = time.perf_counter()
        pbar = tqdm(total=n_total, desc="Transformers scoring")
        try:
            for start in range(0, n_total, max_batch_size):
                end = min(start + max_batch_size, n_total)
                batch_indices = score_order[start:end]
                batch_prompt_ids = [prompt_token_ids[i] for i in batch_indices]
                batch_results = [
                    BatchResult(
                        text=raw_texts[i],
                        log_probs=[],
                        token_ids=all_greedy_tokens[i],
                    )
                    for i in batch_indices
                ]
                batch_lens = [prompt_lengths[i] + len(all_greedy_tokens[i] or []) for i in batch_indices]

                t_batch = time.perf_counter()
                scored_results = attach_attention_maps(model, batch_prompt_ids, batch_results)
                elapsed = time.perf_counter() - t_batch
                for original_idx, br in zip(batch_indices, scored_results):
                    log_likelihoods[original_idx] = br.log_probs
                    all_attention[original_idx] = br.attention
                logging.info(
                    "Scoring batch %d-%d (n=%d, total_tokens=%d-%d): %.2fs (%.2fs/example)",
                    start + 1,
                    end,
                    len(batch_indices),
                    min(batch_lens) if batch_lens else 0,
                    max(batch_lens) if batch_lens else 0,
                    elapsed,
                    elapsed / max(len(batch_indices), 1),
                )
                pbar.update(len(batch_indices))
                _write_progress(args.progress_file, 10.0 + 45.0 * (pbar.n / max(pbar.total, 1)),
                                f"Scoring: {pbar.n}/{pbar.total}")
        finally:
            pbar.close()
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        logging.info("PHASE 2/2 завершена: %.2fs", time.perf_counter() - t_score_start)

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
    try:
        main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        logging.error("generate.main.failed", extra={"attributes": {"error.code": rc, "error.type": "SystemExit"}})
        raise
    except BaseException as e:
        import traceback
        tb = traceback.format_exc()
        logging.error(
            "generate.main.exception",
            extra={"attributes": {"error.type": type(e).__name__, "error.message": str(e)[:500], "traceback": tb[:2000]}},
        )
        raise
