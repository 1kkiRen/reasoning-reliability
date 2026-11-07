"""
Вспомогательные функции генерации текста: одиночная и пакетная генерация
с опциональным сбором карт внимания.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


logger = logging.getLogger(__name__)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _model_input_device(model: Any) -> torch.device:
    try:
        embeddings = model.get_input_embeddings()
        if embeddings is not None:
            return embeddings.weight.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _nested_getattr(obj: Any, names: Tuple[str, ...]) -> Any:
    for name in names:
        obj = getattr(obj, name)
    return obj


def _decoder_layers(model: Any) -> Any:
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ):
        try:
            layers = _nested_getattr(model, path)
            if len(layers) > 0:
                return layers
        except Exception:
            continue
    raise AttributeError("Could not locate decoder layers for attention hooks.")


def _is_attention_tensor(value: Any, total_len: int) -> bool:
    if not torch.is_tensor(value) or not value.is_floating_point():
        return False
    if value.ndim == 3:
        return value.shape[0] > 1 and value.shape[-1] == total_len and value.shape[-2] == total_len
    if value.ndim == 4:
        return value.shape[1] > 1 and value.shape[-1] == total_len and value.shape[-2] == total_len
    return False


def _strip_attention_tensors(
    value: Any,
    total_len: int,
    capture: bool,
) -> Tuple[Any, Optional[torch.Tensor]]:
    if _is_attention_tensor(value, total_len):
        return None, value if capture else None

    captured: Optional[torch.Tensor] = None
    if isinstance(value, tuple):
        stripped = []
        for item in value:
            new_item, item_capture = _strip_attention_tensors(item, total_len, capture)
            if captured is None and item_capture is not None:
                captured = item_capture
            stripped.append(new_item)
        return tuple(stripped), captured

    if isinstance(value, list):
        stripped = []
        for item in value:
            new_item, item_capture = _strip_attention_tensors(item, total_len, capture)
            if captured is None and item_capture is not None:
                captured = item_capture
            stripped.append(new_item)
        return stripped, captured

    return value, None


def _attention_diag(
    attn: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    total_len: int,
) -> Optional[torch.Tensor]:
    if attn.ndim == 4:
        attn = attn[0]
    if attn.ndim != 3:
        return None
    if attn.shape[-2] != total_len or attn.shape[-1] != total_len:
        return None
    gen_block = attn[:, prompt_len : prompt_len + gen_len, prompt_len : prompt_len + gen_len]
    if gen_block.shape[-2] != gen_len or gen_block.shape[-1] != gen_len:
        return None
    return torch.diagonal(gen_block, dim1=-2, dim2=-1).detach().to(torch.float32).cpu()


def _generated_log_probs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    chunk_size: int = 128,
) -> List[float]:
    if gen_len <= 0:
        return []
    if prompt_len <= 0:
        return [-30.0] * gen_len

    ids = input_ids[0] if input_ids.ndim == 2 else input_ids
    out: List[float] = []
    start_pos = prompt_len - 1

    for start in range(0, gen_len, chunk_size):
        end = min(start + chunk_size, gen_len)
        pos_start = start_pos + start
        pos_end = start_pos + end
        chunk_logits = logits[0, pos_start:pos_end].to(torch.float32)
        target_ids = ids[prompt_len + start : prompt_len + end].to(chunk_logits.device)
        valid = (target_ids >= 0) & (target_ids < chunk_logits.shape[-1])

        logsumexp = torch.logsumexp(chunk_logits, dim=-1)
        safe_targets = target_ids.clamp(0, chunk_logits.shape[-1] - 1)
        token_logits = chunk_logits.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        values = token_logits - logsumexp
        values = torch.where(valid, values, torch.full_like(values, -30.0))
        out.extend(float(v) for v in values.detach().cpu().tolist())

    return out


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
    collect_scores = not collect_attention
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            return_dict_in_generate=True,
            output_scores=collect_scores,
        )
    logger.info("TIMER model.generate: %.3fs", time.perf_counter() - t0)

    t0 = time.perf_counter()
    scores = (getattr(outputs, "scores", None) or []) if collect_scores else []
    pad_id = tokenizer.pad_token_id
    results: List[BatchResult] = []
    prompt_token_ids: List[List[int]] = []

    for i in range(len(prompts)):
        input_len = inputs["input_ids"].shape[1]
        gen_ids = outputs.sequences[i][input_len:]
        prompt_ids = inputs["input_ids"][i]
        if "attention_mask" in inputs:
            prompt_ids = prompt_ids[inputs["attention_mask"][i].bool()]
        prompt_token_ids.append(prompt_ids.detach().cpu().tolist())

        gen_list = gen_ids.tolist()
        while gen_list and gen_list[-1] == pad_id:
            gen_list.pop()

        generated_text = tokenizer.decode(gen_list, skip_special_tokens=True)

        log_probs: List[float] = []
        if collect_scores:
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
        del outputs, inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        results = _attach_attention_maps(model, prompt_token_ids, results)
        logger.info("TIMER attention collection: %.3fs", time.perf_counter() - t0)

    return results


# -- сбор внимания \(внутренний метод\) -------------------------------------

def _attach_attention_maps_legacy(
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
        fallback_attn: Optional[torch.Tensor] = None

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
                model_outputs = model(**enc_full, output_attentions=True, use_cache=False)
                attentions = getattr(model_outputs, "attentions", None)
                if attentions is not None and target_layer < len(attentions):
                    layer_attn = attentions[target_layer]
                    if layer_attn is not None:
                        fallback_attn = layer_attn.detach().cpu().float()
        finally:
            handle.remove()
        t_fwd_sum += time.perf_counter() - t_fwd

        if not captured and fallback_attn is not None:
            captured.append(fallback_attn)
            logging.debug(
                "Hook не захватил attention для примера %d — используем fallback из outputs.attentions для слоя %d.",
                idx, target_layer,
            )

        if not captured:
            logging.warning(
                "Hook и fallback не захватили attention для примера %d — слой %d. Пропускаем.",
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


def _attach_attention_maps(
    model: Any,
    prompt_token_ids: List[List[int]],
    results: List[BatchResult],
) -> List[BatchResult]:
    """Collect compact generated-token attention diagonals and teacher-forced log-probs."""
    t_attn_total = time.perf_counter()
    t_fwd_sum = 0.0
    t_postprocess_sum = 0.0
    n_attn = 0
    n_logprob = 0

    try:
        layers = _decoder_layers(model)
    except AttributeError as exc:
        logger.warning("%s AttentionScore will be unavailable.", exc)
        layers = None

    num_layers = len(layers) if layers is not None else int(getattr(model.config, "num_hidden_layers", 1))
    target_layer = num_layers // 2
    device = _model_input_device(model)

    for idx, br in enumerate(results):
        if br.token_ids is None or len(br.token_ids) == 0:
            br.attention = None
            br.log_probs = []
            continue

        prompt_ids = prompt_token_ids[idx]
        full_ids = prompt_ids + br.token_ids
        prompt_len = len(prompt_ids)
        gen_len = len(br.token_ids)
        total_len = len(full_ids)

        if prompt_len <= 0 or gen_len <= 0 or total_len <= prompt_len:
            logger.warning(
                "Invalid attention dimensions: prompt_len=%d, gen_len=%d, total_len=%d. Skipping.",
                prompt_len, gen_len, total_len,
            )
            br.attention = None
            br.log_probs = [-30.0] * max(gen_len, 0)
            continue

        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        captured_diag: Optional[torch.Tensor] = None
        handles = []

        if layers is not None:
            def make_pre_hook(layer_idx: int):
                def _pre_hook(module: Any, args: Any, kwargs: Dict[str, Any]) -> Any:
                    if layer_idx != target_layer:
                        return None
                    updated_kwargs = dict(kwargs)
                    updated_kwargs["output_attentions"] = True
                    return args, updated_kwargs

                return _pre_hook

            def make_hook(layer_idx: int):
                def _hook(module: Any, inp: Any, out: Any) -> Any:
                    nonlocal captured_diag
                    stripped, captured = _strip_attention_tensors(
                        out,
                        total_len,
                        capture=layer_idx == target_layer,
                    )
                    if captured is not None and captured_diag is None:
                        diag = _attention_diag(captured, prompt_len, gen_len, total_len)
                        if diag is not None:
                            captured_diag = diag
                    return stripped

                return _hook

            for layer_idx, layer in enumerate(layers):
                hook_module = getattr(layer, "self_attn", layer)
                handles.append(
                    hook_module.register_forward_pre_hook(make_pre_hook(layer_idx), with_kwargs=True)
                )
                handles.append(hook_module.register_forward_hook(make_hook(layer_idx)))

        t_fwd = time.perf_counter()
        model_outputs = None
        try:
            try:
                with torch.inference_mode():
                    model_outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_attentions=False,
                        use_cache=False,
                    )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom(exc) or layers is None:
                    raise
                logger.warning(
                    "Attention forward OOM for example %d (seq_len=%d). Retrying logits only.",
                    idx,
                    total_len,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for handle in handles:
                    handle.remove()
                handles = []
                captured_diag = None
                with torch.inference_mode():
                    model_outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_attentions=False,
                        use_cache=False,
                    )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if _is_oom(exc):
                logger.warning(
                    "Log-prob forward OOM for example %d (seq_len=%d). Using -30.0 placeholders.",
                    idx,
                    total_len,
                )
                br.log_probs = [-30.0] * gen_len
                br.attention = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise
        finally:
            for handle in handles:
                handle.remove()
        t_fwd_sum += time.perf_counter() - t_fwd

        t_pp = time.perf_counter()
        if model_outputs is not None and getattr(model_outputs, "logits", None) is not None:
            br.log_probs = _generated_log_probs(model_outputs.logits, input_ids, prompt_len, gen_len)
            n_logprob += 1
        elif not br.log_probs:
            br.log_probs = [-30.0] * gen_len

        if captured_diag is None:
            logger.warning(
                "Hook did not capture attention for example %d at layer %d; storing log-probs only.",
                idx,
                target_layer,
            )
            br.attention = None
        else:
            diag = captured_diag.numpy().astype(np.float32, copy=False)
            valid = np.isfinite(diag) & (diag > 0)
            valid_pct = 100.0 * float(valid.sum()) / max(diag.size, 1)
            logger.debug(
                "ATTN diag example %d: shape=%s, valid%%=%.1f, sample=%s",
                idx,
                diag.shape,
                valid_pct,
                diag[0, : min(5, diag.shape[1])] if diag.size else [],
            )

            if valid_pct == 0.0:
                logger.warning("Attention diagonal has 0%% valid values for example %d. Skipping.", idx)
                br.attention = None
            else:
                br.attention = diag[np.newaxis, :, :]
                n_attn += 1

        t_postprocess_sum += time.perf_counter() - t_pp

        del model_outputs, input_ids, attention_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(
        "TIMER attn/logprobs %d examples: attention=%d, logprobs=%d, forward=%.2fs, postprocess=%.2fs, total=%.2fs",
        len(results),
        n_attn,
        n_logprob,
        t_fwd_sum,
        t_postprocess_sum,
        time.perf_counter() - t_attn_total,
    )
    return results


def attach_attention_maps(
    model: Any,
    prompt_token_ids: List[List[int]],
    results: List[BatchResult],
) -> List[BatchResult]:
    """Public wrapper for teacher-forced log-prob and attention collection."""
    return _attach_attention_maps(model, prompt_token_ids, results)
