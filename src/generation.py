"""
Вспомогательные функции генерации текста: одиночная и пакетная генерация
с опциональным сбором карт внимания.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


logger = logging.getLogger(__name__)


# -- вспомогательная функция для dtype --------------------------------------

def resolve_dtype(value: Optional[str]) -> torch.dtype:
    if not value:
        return torch.float16
    v = str(value).lower()
    if v in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if v in {"float32", "fp32"}:
        return torch.float32
    return torch.float16


# -- контейнер результатов --------------------------------------------------

@dataclass
class BatchResult:
    """Result of a single generation for one prompt."""
    text: str
    log_probs: List[float]
    token_ids: Optional[List[int]] = None
    attention: Optional[np.ndarray] = None  # агрегированная карта внимания (опционально)


# -- генерация одного примера -----------------------------------------------

def generate_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> Tuple[str, List[float]]:
    """Генерирует текст и возвращает ``(сгенерированный_текст, список_логарифмических_вероятностей)``."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        formatted_prompt = prompt

    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            return_dict_in_generate=True,
            output_scores=True,
        )

    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    scores = outputs.scores or []
    log_probs: List[float] = []
    for step_idx, token_id in enumerate(generated_ids.tolist()):
        if step_idx < len(scores):
            logits = scores[step_idx].to(torch.float32).squeeze(0)
            logsumexp = torch.logsumexp(logits, dim=0)
            if 0 <= token_id < logits.numel():
                lp = float((logits[token_id] - logsumexp).item())
            else:
                lp = -30.0
        else:
            lp = -30.0
        log_probs.append(lp)

    return generated_text, log_probs


# -- пакетная генерация -----------------------------------------------------

def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    collect_attention: bool = False,
) -> List[BatchResult]:
    """Пакетная генерация: обрабатывает *все* промпты за один проход.

    Если *collect_attention* равно ``True``, выполняется отдельный прямой
    проход для сбора карт внимания (необходимо для ECE AttentionScore).
    """
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        t0 = time.perf_counter()
        formatted_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        logger.info("TIMER chat_template formatting: %.3fs", time.perf_counter() - t0)
    else:
        formatted_prompts = prompts

    t0 = time.perf_counter()
    inputs = tokenizer(
        formatted_prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(model.device)
    logger.info("TIMER tokenization + to(device): %.3fs", time.perf_counter() - t0)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            return_dict_in_generate=True,
            output_scores=True,
        )
    logger.info("TIMER model.generate: %.3fs", time.perf_counter() - t0)

    t0 = time.perf_counter()
    scores = outputs.scores or []
    pad_id = tokenizer.pad_token_id
    results: List[BatchResult] = []

    for i in range(len(prompts)):
        input_len = inputs["input_ids"].shape[1]
        gen_ids = outputs.sequences[i][input_len:]

        gen_list = gen_ids.tolist()
        while gen_list and gen_list[-1] == pad_id:
            gen_list.pop()

        generated_text = tokenizer.decode(gen_list, skip_special_tokens=True)

        log_probs: List[float] = []
        for step_idx, token_id in enumerate(gen_list):
            if step_idx < len(scores):
                logits = scores[step_idx][i].to(torch.float32)
                log_softmax = logits - torch.logsumexp(logits, dim=0)
                if 0 <= token_id < logits.numel():
                    lp = float(log_softmax[token_id].item())
                else:
                    lp = -30.0
            else:
                lp = -30.0
            log_probs.append(lp)

        br = BatchResult(
            text=generated_text,
            log_probs=log_probs,
            token_ids=gen_list if collect_attention else None,
        )
        results.append(br)

    logger.info("TIMER log-prob extraction: %.3fs", time.perf_counter() - t0)

    if collect_attention:
        # Перед циклом сбора attention даём CUDA-аллокатору шанс вернуть память
        # после model.generate с большим батчем.
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        results = _attach_attention_maps(model, tokenizer, prompts, results)
        logger.info("TIMER attention collection: %.3fs", time.perf_counter() - t0)

    return results


# -- сбор внимания \(внутренний метод\) -------------------------------------

def _attach_attention_maps(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    results: List[BatchResult],
) -> List[BatchResult]:
    """Прямой проход по каждой паре (промпт + генерация) для сбора внимания.

    Каждый пример обрабатывается отдельно, чтобы избежать ошибок OOM / CUDA
    при работе с длинными последовательностями на многогпу-конфигурациях.
    Сохраняется только средний слой внимания для экономии VRAM.
    """
    t_attn_total = time.perf_counter()
    t_fwd_sum = 0.0
    t_postprocess_sum = 0.0
    n_processed = 0

    for idx, br in enumerate(results):
        if br.token_ids is None or len(br.token_ids) == 0:
            br.attention = None
            continue

        full_text = prompts[idx] + br.text
        enc_full = tokenizer(full_text, return_tensors="pt").to(model.device)
        enc_prompt = tokenizer(prompts[idx], return_tensors="pt")

        total_len = enc_full["input_ids"].shape[1]
        prompt_len = enc_prompt["input_ids"].shape[1]

        if prompt_len >= total_len or prompt_len < 0 or total_len <= 0:
            logging.warning(
                "Invalid attention dimensions: prompt_len=%d, total_len=%d. Skipping.",
                prompt_len, total_len,
            )
            br.attention = None
            continue

        gen_len = total_len - prompt_len
        if gen_len <= 0:
            logging.warning("Generated length non-positive (%d). Skipping.", gen_len)
            br.attention = None
            continue

        logging.debug(
            "Example %d: total_len=%d, prompt_len=%d, gen_len=%d, token_ids_len=%d",
            idx, total_len, prompt_len, gen_len, len(br.token_ids),
        )
        logger.debug(
            "ATTN example %d: total_len=%d, prompt_len=%d, gen_len=%d, token_ids_len=%d",
            idx, total_len, prompt_len, gen_len, len(br.token_ids),
        )

        # Используем hook чтобы хватать внимание только среднего слоя.
        # output_attentions=True без хука хранит все слои одновременно на GPU —
        # для длинных последовательностей это может быть десятки GB.
        num_layers = model.config.num_hidden_layers
        target_layer = num_layers // 2
        captured: list = []

        def _hook(module: Any, inp: Any, out: Any) -> None:  # noqa: ANN401
            # Qwen2DecoderLayer возвращает (hidden_states, self_attn_weights)
            # при output_attentions=True. self_attn_weights — индекс 1.
            if len(captured) == 0 and len(out) > 1 and out[1] is not None:
                captured.append(out[1].detach().cpu().float())

        # Регистрируем hook на целевой слой
        layers = model.model.layers  # type: ignore[attr-defined]
        handle = layers[target_layer].register_forward_hook(_hook)

        t_fwd = time.perf_counter()
        try:
            with torch.no_grad():
                # use_cache=False: не создаём KV-кэш (экономия памяти).
                # output_attentions=True: слой вычисляет веса внимания;
                # hook хватает только средний слой и сразу переносит его на CPU.
                model(**enc_full, output_attentions=True, use_cache=False)
        finally:
            handle.remove()
        t_fwd_sum += time.perf_counter() - t_fwd

        if not captured:
            logging.warning(
                "Hook не захватил attention для примера %d —слой %d. Пропускаем.",
                idx, target_layer,
            )
            br.attention = None
            continue
        t_pp = time.perf_counter()
        # captured[0]: Tensor (1, heads, seq, seq) on CPU, float32
        attn = captured[0][0].numpy()  # → (heads, seq, seq)
        del captured[:]
        attn = attn[np.newaxis, :, :, :].astype(np.float32)  # (1, heads, seq, seq)

        nan_pct = 100 * np.isnan(attn).sum() / attn.size
        diag_sample = np.diag(attn[0, 0, :, :])
        diag_valid_pct = 100 * np.sum(~np.isnan(diag_sample) & (diag_sample > 0)) / len(diag_sample)
        logger.debug(
            "ATTN shape: %s, dtype=%s, NaN%%=%.1f, diag_valid%%=%.1f",
            attn.shape, attn.dtype, nan_pct, diag_valid_pct,
        )

        if diag_valid_pct == 0:
            logging.warning("Attention diagonal has 0%% valid values. Skipping.")
            br.attention = None
            continue

        if attn.shape[2] != total_len or attn.shape[3] != total_len:
            logging.warning(
                "Attention shape mismatch: expected (*, *, %d, %d), got %s. Skipping.",
                total_len, total_len, attn.shape,
            )
            br.attention = None
            continue

        attn_gen = attn[:, :, prompt_len:, prompt_len:].copy()

        gen_diag = np.diag(attn_gen[0, 0, :, :])
        gen_diag_valid_pct = 100 * np.sum(~np.isnan(gen_diag) & (gen_diag > 0)) / max(len(gen_diag), 1)
        logger.debug(
            "ATTN gen shape: %s, diag_valid%%=%.1f, sample=%s",
            attn_gen.shape, gen_diag_valid_pct, gen_diag[:5],
        )

        if gen_diag_valid_pct == 0:
            logging.warning("Generated attention diagonal 0%% valid. Skipping.")
            br.attention = None
            continue

        if attn_gen.shape[2] != gen_len or attn_gen.shape[3] != gen_len:
            logging.warning(
                "Generated attention shape mismatch: expected (*, *, %d, %d), got %s. Skipping.",
                gen_len, gen_len, attn_gen.shape,
            )
            br.attention = None
            continue

        br.attention = attn_gen
        t_postprocess_sum += time.perf_counter() - t_pp
        n_processed += 1

    logger.info(
        "TIMER attn %d examples: forward=%.2fs, postprocess=%.2fs, total=%.2fs",
        n_processed, t_fwd_sum, t_postprocess_sum, time.perf_counter() - t_attn_total,
    )
    return results
