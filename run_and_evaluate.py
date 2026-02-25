import argparse
import math
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


import importlib
import types as _types

def _ensure_package(name: str, path: str) -> None:
    """Register a bare namespace package in sys.modules if not already loaded."""
    if name not in sys.modules:
        mod = _types.ModuleType(name)
        mod.__path__ = [path]
        mod.__package__ = name
        sys.modules[name] = mod

_src = str(__import__("pathlib").Path(__file__).resolve().parent / "lm-polygraph" / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

_base = f"{_src}/lm_polygraph"
_ensure_package("lm_polygraph",                    _base)
_ensure_package("lm_polygraph.estimators",         f"{_base}/estimators")
_ensure_package("lm_polygraph.generation_metrics",  f"{_base}/generation_metrics")
_ensure_package("lm_polygraph.ue_metrics",          f"{_base}/ue_metrics")
_ensure_package("lm_polygraph.utils",               f"{_base}/utils")

from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.generation_metrics.accuracy import AccuracyMetric
from lm_polygraph.generation_metrics.bert_score import BertScoreMetric
from lm_polygraph.ue_metrics.pred_rej_area import PredictionRejectionArea
from lm_polygraph.ue_metrics.roc_auc import ROCAUC
from lm_polygraph.ue_metrics.ue_metric import get_random_scores, normalize_metric
from lm_polygraph.ue_metrics.ece import ECE

try:
    from lm_polygraph.estimators.attention_score import AttentionScore
    _ATTENTIONSCORE_AVAILABLE = True
except Exception:
    _ATTENTIONSCORE_AVAILABLE = False

try:
    from lm_polygraph.estimators.semantic_entropy import SemanticEntropy
    _SE_AVAILABLE = True
except Exception:
    _SE_AVAILABLE = False

try:
    from lm_polygraph.utils.deberta import Deberta
    _DEBERTA_AVAILABLE = True
except Exception:
    _DEBERTA_AVAILABLE = False


# ── config loading ─────────────────────────────────────────────────────────
from config_loader import (
    list_configs,
    load_dataset_config,
    load_model_config,
    load_prompt_config,
    load_runtime_config,
)

QUALITY_METRICS = ["accuracy", "bertscore"]


# ── answer extraction helpers ──────────────────────────────────────────────
def extract_boxed_content(text: str) -> Optional[str]:
    marker = "\\boxed"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            return None
        brace_start = text.find("{", idx + len(marker))
        if brace_start == -1:
            return None
        depth = 0
        for pos in range(brace_start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start + 1 : pos].strip()
        start = idx + len(marker)


def extract_gsm8k_gold_answer(solution: str) -> str:
    if "####" in solution:
        return solution.split("####")[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def parse_gold_answer(ds_cfg: Dict[str, Any], row: Dict[str, Any]) -> str:
    if ds_cfg["solution_col"]:
        return str(row.get(ds_cfg["answer_col"], "") or "")
    return extract_gsm8k_gold_answer(str(row.get(ds_cfg["answer_col"], "") or ""))


# ── generation ─────────────────────────────────────────────────────────────
def resolve_dtype(value: Optional[str]) -> torch.dtype:
    if not value:
        return torch.float16
    v = str(value).lower()
    if v in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if v in {"float32", "fp32"}:
        return torch.float32
    return torch.float16


def generate_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> Tuple[str, List[float]]:
    """
    Generate text and return (generated_text, list_of_log_probs).
    log_probs[i] = log p(token_i | context).
    """
    # Apply chat template if available (for Instruct models like Qwen2.5-Math-Instruct)
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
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


@dataclass
class BatchResult:
    """Result of a single generation for one prompt."""
    text: str
    log_probs: List[float]
    token_ids: Optional[List[int]] = None
    full_log_probs: Optional[np.ndarray] = None   # (seq_len, vocab_size)
    attention: Optional[np.ndarray] = None          # aggregated attention map


def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    full_logprobs: bool = False,
    collect_attention: bool = False,
) -> List[BatchResult]:
    """
    Batched generation: process *all* prompts in one forward pass.
    Returns list of BatchResult.

    Extra keyword arguments:
        full_logprobs   – if True, store full-vocabulary log-probs per token
                          (needed for AttentionScore ECE).
        collect_attention – if True, perform a separate forward pass over the
                           generated sequence to capture attention maps
                           (needed for AttentionScore ECE).
    """
    # Apply chat template if available (for Instruct models like Qwen2.5-Math-Instruct)
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
    else:
        formatted_prompts = prompts

    inputs = tokenizer(
        formatted_prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(model.device)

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

    scores = outputs.scores or []          # len == max generated steps
    pad_id = tokenizer.pad_token_id
    results: List[BatchResult] = []

    for i in range(len(prompts)):
        input_len = inputs["input_ids"].shape[1]
        gen_ids = outputs.sequences[i][input_len:]

        # strip trailing pad / eos
        gen_list = gen_ids.tolist()
        while gen_list and gen_list[-1] == pad_id:
            gen_list.pop()

        generated_text = tokenizer.decode(gen_list, skip_special_tokens=True)

        log_probs: List[float] = []
        full_lp_rows: List[np.ndarray] = []  # only populated when full_logprobs=True
        for step_idx, token_id in enumerate(gen_list):
            if step_idx < len(scores):
                logits = scores[step_idx][i].to(torch.float32)
                log_softmax = logits - torch.logsumexp(logits, dim=0)
                if 0 <= token_id < logits.numel():
                    lp = float(log_softmax[token_id].item())
                else:
                    lp = -30.0
                if full_logprobs:
                    full_lp_rows.append(log_softmax.cpu().numpy())
            else:
                lp = -30.0
            log_probs.append(lp)

        br = BatchResult(
            text=generated_text,
            log_probs=log_probs,
            token_ids=gen_list if (full_logprobs or collect_attention) else None,
            full_log_probs=np.stack(full_lp_rows, axis=0) if full_lp_rows else None,
        )
        results.append(br)

    # ── optional: collect attention maps via a separate forward pass ──
    if collect_attention:
        results = _attach_attention_maps(model, tokenizer, prompts, results)

    return results


def _attach_attention_maps(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    results: List[BatchResult],
) -> List[BatchResult]:
    """Run a forward pass over each (prompt + generation) to capture attention.

    We process one example at a time to avoid OOM (attention tensors are large).
    For each example, we collect a 4D attention tensor in shape
    (1, heads, seq, seq): only a single (middle) layer is kept to reduce RAM.
    """
    import logging
    
    # First pass: collect attention tensors
    for idx, br in enumerate(results):
        if br.token_ids is None or len(br.token_ids) == 0:
            br.attention = None
            continue
        
        # Tokenize prompt and full text separately to get accurate lengths
        full_text = prompts[idx] + br.text
        enc_full = tokenizer(full_text, return_tensors="pt").to(model.device)
        enc_prompt = tokenizer(prompts[idx], return_tensors="pt").to(model.device)
        
        total_len = enc_full["input_ids"].shape[1]
        prompt_len = enc_prompt["input_ids"].shape[1]
        
        # Validate dimensions
        if prompt_len >= total_len or prompt_len < 0 or total_len <= 0:
            logging.warning(
                f"Invalid attention dimensions: prompt_len={prompt_len}, "
                f"total_len={total_len}. Skipping attention for this example."
            )
            br.attention = None
            continue
        
        gen_len = total_len - prompt_len
        if gen_len <= 0:
            logging.warning(
                f"Generated length is non-positive: gen_len={gen_len}. "
                f"Skipping attention for this example."
            )
            br.attention = None
            continue
        
        logging.debug(f"Example {idx}: total_len={total_len}, prompt_len={prompt_len}, gen_len={gen_len}, token_ids_len={len(br.token_ids)}")
        print(f"[ATTN_DEBUG] Example {idx}: total_len={total_len}, prompt_len={prompt_len}, gen_len={gen_len}, token_ids_len={len(br.token_ids)}", file=sys.stderr)
        
        with torch.no_grad():
            fwd = model(**enc_full, output_attentions=True)
        
        # fwd.attentions: tuple of (batch, heads, seq, seq) per layer
        # Stack to preserve layer information: (layers, batch, heads, seq, seq)
        attn = torch.stack(fwd.attentions, dim=0)  # (layers, batch, heads, seq, seq)
        attn = attn[:, 0, :, :, :].cpu().float().numpy()  # (layers, heads, seq, seq)
        # Keep only one layer (middle) to reduce RAM usage.
        mid_layer_idx = attn.shape[0] // 2
        attn = attn[mid_layer_idx:mid_layer_idx + 1]
        # Convert to float32 to avoid precision issues with float16
        attn = attn.astype(np.float32)
        
        nan_percentage = 100 * np.isnan(attn).sum() / attn.size
        # Check diagonal validity: for sliding-window attention, overall NaN% can be
        # very high (>95%) but the diagonal (self-attention) values are still valid.
        mid_layer = 0
        diag_sample = np.diag(attn[mid_layer, 0, :, :])
        diag_valid_pct = 100 * np.sum(~np.isnan(diag_sample) & (diag_sample > 0)) / len(diag_sample)
        print(f"[ATTN_DEBUG] Attention shape: {attn.shape}, dtype={attn.dtype}, "
              f"NaN%={nan_percentage:.1f}, diag_valid%={diag_valid_pct:.1f}", file=sys.stderr)
        
        # Skip only if diagonal values are completely invalid
        if diag_valid_pct == 0:
            logging.warning(
                f"Attention diagonal has 0% valid values. "
                f"Skipping AttentionScore for this example."
            )
            br.attention = None
            continue
        
        logging.debug(f"Attention shape: {attn.shape}, dtype={attn.dtype}, min={np.nanmin(attn):.6f}, max={np.nanmax(attn):.6f}, has_nan={np.isnan(attn).any()}")
        
        # Validate attention tensor shape
        if attn.shape[2] != total_len or attn.shape[3] != total_len:
            logging.warning(
                f"Attention shape mismatch: expected ({attn.shape[0]}, {attn.shape[1]}, "
                f"{total_len}, {total_len}), got {attn.shape}. "
                f"Skipping attention for this example."
            )
            br.attention = None
            continue
        
        # Slice to only generated tokens: (layers, heads, gen_len, gen_len)
        attn_gen = attn[:, :, prompt_len:, prompt_len:].copy()
        
        # Check diagonal validity in generated portion
        gen_diag = np.diag(attn_gen[mid_layer, 0, :, :])
        gen_diag_valid_pct = 100 * np.sum(~np.isnan(gen_diag) & (gen_diag > 0)) / max(len(gen_diag), 1)
        print(f"[ATTN_DEBUG] Generated attention shape: {attn_gen.shape}, "
              f"diag_valid%={gen_diag_valid_pct:.1f}, sample={gen_diag[:5]}", file=sys.stderr)
        
        # Skip only if generated diagonal is completely invalid
        if gen_diag_valid_pct == 0:
            logging.warning(
                f"Generated attention diagonal has 0% valid values. "
                f"Skipping AttentionScore for this example."
            )
            br.attention = None
            continue
        
        logging.debug(f"Generated attention shape: {attn_gen.shape}, min={np.nanmin(attn_gen):.6f}, max={np.nanmax(attn_gen):.6f}, has_nan={np.isnan(attn_gen).any()}")
        
        # Final validation
        if attn_gen.shape[2] != gen_len or attn_gen.shape[3] != gen_len:
            logging.warning(
                f"Generated attention shape mismatch: expected ({attn_gen.shape[0]}, "
                f"{attn_gen.shape[1]}, {gen_len}, {gen_len}), "
                f"got {attn_gen.shape}. Skipping attention for this example."
            )
            br.attention = None
            continue
        
        br.attention = attn_gen
    
    return results


def generate_samples(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    max_tokens: int,
    num_samples: int,
    temperature: float,
    top_p: float,
) -> Tuple[List[List[str]], List[List[float]]]:
    """Generate *num_samples* sampled completions per prompt.

    Returns:
        sample_texts  – list (len=batch) of lists (len=num_samples) of strings.
        sample_log_probs – list (len=batch) of lists (len=num_samples) of floats
                           (mean log-prob of each sample).
    """
    all_texts: List[List[str]] = [[] for _ in prompts]
    all_lps: List[List[float]] = [[] for _ in prompts]

    # Apply chat template if available (for Instruct models like Qwen2.5-Math-Instruct)
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
    else:
        formatted_prompts = prompts

    inputs = tokenizer(
        formatted_prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(model.device)
    pad_id = tokenizer.pad_token_id

    for _ in range(num_samples):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                return_dict_in_generate=True,
                output_scores=True,
            )
        scores = outputs.scores or []
        input_len = inputs["input_ids"].shape[1]

        for i in range(len(prompts)):
            gen_ids = outputs.sequences[i][input_len:].tolist()
            while gen_ids and gen_ids[-1] == pad_id:
                gen_ids.pop()
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            all_texts[i].append(text)

            # mean log-prob for this sample
            lps: List[float] = []
            for step_idx, token_id in enumerate(gen_ids):
                if step_idx < len(scores):
                    logits = scores[step_idx][i].to(torch.float32)
                    log_softmax = logits - torch.logsumexp(logits, dim=0)
                    if 0 <= token_id < logits.numel():
                        lps.append(float(log_softmax[token_id].item()))
                    else:
                        lps.append(-30.0)
                else:
                    lps.append(-30.0)
            mean_lp = float(np.mean(lps)) if lps else -30.0
            all_lps[i].append(mean_lp)

    return all_texts, all_lps


# ── semantic clustering helpers ────────────────────────────────────────────
def compute_semantic_classes_entail(
    sample_texts: List[List[str]],
    nli_model: Any,
    nli_batch_size: int = 10,
) -> Dict[str, Any]:
    """Cluster sampled texts per input into semantic equivalence classes
    using a DeBERTa NLI model.

    Returns a dict with ``class_to_sample`` and ``sample_to_class`` – the
    same structure that :class:`SemanticEntropy` expects under the key
    ``semantic_classes_entail``.
    """
    import torch.nn as nn

    deberta = nli_model.deberta
    deberta_tok = nli_model.deberta_tokenizer
    device = nli_model.device
    ent_id = deberta.config.label2id["ENTAILMENT"]
    softmax = nn.Softmax(dim=1)

    sample_to_class: Dict[int, Dict[int, int]] = {}
    class_to_sample: Dict[int, List[List[int]]] = {}

    for idx, texts in enumerate(sample_texts):
        n = len(texts)
        # Build pairwise entailment matrix (n x n boolean)
        is_entail = np.zeros((n, n), dtype=bool)
        np.fill_diagonal(is_entail, True)
        pairs_ij: List[Tuple[int, int]] = []
        for ii in range(n):
            for jj in range(n):
                if ii != jj:
                    pairs_ij.append((ii, jj))

        if pairs_ij:
            # Batched NLI
            fwd_ent = []
            for start in range(0, len(pairs_ij), nli_batch_size):
                batch_pairs = pairs_ij[start:start + nli_batch_size]
                first_texts = [texts[a] for a, _ in batch_pairs]
                second_texts = [texts[b] for _, b in batch_pairs]
                encoded = deberta_tok.batch_encode_plus(
                    list(zip(first_texts, second_texts)),
                    padding=True,
                    return_tensors="pt",
                    truncation=False,
                )
                max_len = 2048
                if encoded["input_ids"].shape[1] > max_len:
                    encoded["input_ids"] = encoded["input_ids"][:, :max_len]
                    if "attention_mask" in encoded:
                        encoded["attention_mask"] = encoded["attention_mask"][:, :max_len]
                    if "token_type_ids" in encoded:
                        encoded["token_type_ids"] = encoded["token_type_ids"][:, :max_len]
                encoded = encoded.to(device)
                with torch.no_grad():
                    logits = deberta(**encoded).logits
                probs = softmax(logits)
                fwd_ent.extend((probs[:, ent_id] > 0.5).cpu().tolist())

            for k, (ii, jj) in enumerate(pairs_ij):
                is_entail[ii, jj] = fwd_ent[k]

        # Greedy clustering: assign samples to classes via bidirectional entailment.
        s2c: Dict[int, int] = {0: 0}
        c2s: List[List[int]] = [[0]]
        for i in range(1, n):
            assigned = False
            for cid in range(len(c2s)):
                rep = c2s[cid][0]
                if is_entail[rep, i] and is_entail[i, rep]:
                    c2s[cid].append(i)
                    s2c[i] = cid
                    assigned = True
                    break
            if not assigned:
                s2c[i] = len(c2s)
                c2s.append([i])

        sample_to_class[idx] = s2c
        class_to_sample[idx] = c2s

    return {
        "sample_to_class": sample_to_class,
        "class_to_sample": class_to_sample,
    }


# ── metric computation (lm-polygraph) ─────────────────────────────────────
def compute_metrics(
    preds: List[str],
    golds: List[str],
    log_likelihoods: List[List[float]],
    quality_metric: str,
    bert_scorer: Optional[BertScoreMetric],
    auroc_threshold: float,
    extra_stats: Optional[Dict[str, Any]] = None,
    compute_attention_score: bool = True,
    attention_score_layer: Optional[int] = None,
    compute_prr: bool = True,
    compute_auroc: bool = True,
    compute_ece: bool = True,
    compute_semantic_entropy: bool = True,
) -> Dict[str, Optional[float]]:
    """Compute quality, PRR, AUROC **and** ECE metrics.

    ECE is computed for three uncertainty estimators:
      * Perplexity  – always available (uses greedy_log_likelihoods).
      * AttentionScore        – requires greedy_log_probs, greedy_tokens,
                       forwardpass_attention_weights, tokenizer in *extra_stats*.
      * SemanticEntropy – requires sample_log_probs, sample_texts,
                          semantic_classes_entail in *extra_stats*.

    If the required statistics are missing the corresponding ECE value
    is returned as ``None``.
    """
    if not preds:
        return {}

    stats: Dict[str, Any] = {
        "greedy_texts": preds,
        "greedy_log_likelihoods": log_likelihoods,
    }
    if extra_stats:
        stats.update(extra_stats)

    # quality (target signal)
    accuracy_metric = AccuracyMetric()
    acc_scores = accuracy_metric(stats, golds)
    accuracy = float(np.mean(acc_scores))

    if quality_metric == "bertscore":
        assert bert_scorer is not None
        quality = np.clip(bert_scorer(stats, golds), 0.0, 1.0)
    else:
        quality = acc_scores.astype(np.float64)

    mean_quality = float(np.mean(quality))

    # uncertainty (lm-polygraph Perplexity)
    ue = Perplexity()(stats)

    # PRR
    prr_val = None
    prr_norm = None
    if compute_prr:
        prr_metric = PredictionRejectionArea()
        target = quality.tolist()
        try:
            prr_val = float(prr_metric(ue.tolist(), target))
        except Exception:
            prr_val = None

        if prr_val is not None:
            try:
                oracle_prr = float(prr_metric((-quality).tolist(), target))
                random_prr = get_random_scores(prr_metric, target)
                prr_norm = float(normalize_metric(prr_val, oracle_prr, random_prr))
            except Exception:
                pass

    # AUROC
    auroc_val = None
    if compute_auroc:
        binary = (quality >= auroc_threshold).astype(float) if quality_metric == "bertscore" else quality
        if len(set(binary.tolist())) < 2:
            auroc_val = None
        else:
            try:
                auroc_val = float(ROCAUC()((-ue).tolist(), binary.tolist()))
            except Exception as e:
                import logging
                logging.warning(f"AUROC computation failed: {e}")
                auroc_val = None
    else:
        binary = (quality >= auroc_threshold).astype(float) if quality_metric == "bertscore" else quality

    # ── ECE (Expected Calibration Error) ─────────────────────────────────
    ece_metric = ECE(normalize=True) if compute_ece else None
    binary_ece = binary  # same binarised quality signal used for AUROC

    # ECE – Perplexity (always available)
    ece_perplexity = None
    if compute_ece:
        try:
            ece_perplexity = float(ece_metric(ue.tolist(), binary_ece.tolist()))
        except Exception as e:
            import logging
            logging.warning(f"Perplexity ECE computation failed: {e}")
            ece_perplexity = None

    # ECE – AttentionScore
    _attention_score_keys = {"greedy_tokens", "forwardpass_attention_weights"}
    ece_attention_score: Optional[float] = None
    if compute_attention_score and _ATTENTIONSCORE_AVAILABLE and _attention_score_keys.issubset(stats):
        # AttentionScore operates on input attention patterns regardless of output length.
        # Skip the word-count check as it was overly restrictive for short-answer datasets.
        try:
            # Use pre-computed layer to avoid accessing deleted model object
            attention_score_est = AttentionScore(layer=attention_score_layer)
            attention_score_ue = attention_score_est(stats)
            if np.all(np.isnan(attention_score_ue)):
                import logging
                logging.warning("AttentionScore produced all-NaN scores; setting ECE-AttentionScore to None.")
                ece_attention_score = None
            else:
                ece_attention_score = float(ece_metric(attention_score_ue.tolist(), binary_ece.tolist()))
        except Exception as e:
            import logging
            logging.warning(f"AttentionScore ECE computation failed: {e}")
            ece_attention_score = None

    # ECE – Semantic Entropy
    _se_keys = {"sample_log_probs", "sample_texts", "semantic_classes_entail"}
    ece_semantic_entropy: Optional[float] = None
    if compute_semantic_entropy and _SE_AVAILABLE and _se_keys.issubset(stats):
        try:
            se_ue = SemanticEntropy()(stats)
            ece_semantic_entropy = float(ece_metric(se_ue.tolist(), binary_ece.tolist()))
        except Exception as e:
            import logging
            logging.warning(f"Semantic Entropy ECE computation failed: {e}")
            ece_semantic_entropy = None

    return {
        "accuracy": accuracy,
        "mean_quality": mean_quality,
        "prr": prr_val,
        "prr_norm": prr_norm,
        "auroc": auroc_val,
        "ece_perplexity": ece_perplexity,
        "ece_attention_score": ece_attention_score,
        "ece_semantic_entropy": ece_semantic_entropy,
    }


# ── formatting ─────────────────────────────────────────────────────────────
def _fmt(v: Optional[float], d: int) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def render_markdown(headers: List[str], rows: List[List[str]]) -> str:
    w = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(c))
    hdr = "| " + " | ".join(h.ljust(wi) for h, wi in zip(headers, w)) + " |"
    sep = "| " + " | ".join("-" * wi for wi in w) + " |"
    body = ["| " + " | ".join(c.ljust(wi) for c, wi in zip(r, w)) + " |" for r in rows]
    return "\n".join([hdr, sep] + body)


def render_latex(headers: List[str], rows: List[List[str]]) -> str:
    align = "ll" + "r" * (len(headers) - 2)
    hdr = " & ".join(headers) + " \\\\"
    body = [" & ".join(r) + " \\\\" for r in rows]
    return "\n".join(
        [f"\\begin{{tabular}}{{{align}}}", "\\hline", hdr, "\\hline"]
        + body
        + ["\\hline", "\\end{tabular}"]
    )


# ── CLI ────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    available_datasets = list_configs("dataset")
    available_models = list_configs("model")
    available_prompts = list_configs("prompt")
    available_runtimes = list_configs("runtime")

    p = argparse.ArgumentParser(
        description="Generate answers + compute PRR/AUROC in one run."
    )
    # ── config selectors ──
    p.add_argument("--dataset", required=True, choices=available_datasets,
                   help="Dataset config name (from configs/dataset/).")
    p.add_argument("--model-config", default="qwen2_5_math_1_5b",
                   choices=available_models,
                   help="Model config name (from configs/model/).")
    p.add_argument("--prompt-config", default="qwen_math",
                   choices=available_prompts,
                   help="Prompt config name (from configs/prompt/).")
    p.add_argument("--runtime-config", default="default",
                   choices=available_runtimes,
                   help="Runtime config name (from configs/runtime/).")
    # ── CLI overrides (take precedence over config values) ──
    p.add_argument("--model", default=None,
                   help="Override model name/path from config.")
    p.add_argument("--dtype", default=None,
                   help="Override model dtype (float16/bfloat16/float32).")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit number of dataset examples (overrides config).")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="Max new tokens to generate (overrides config).")
    p.add_argument("--do-sample", action="store_true", default=None,
                   help="Force sampling instead of greedy decoding.")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (overrides config).")
    p.add_argument("--top-p", type=float, default=None,
                   help="Top-p nucleus sampling (overrides config).")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility (Python/NumPy/Torch).")
    # ── evaluation settings ──
    p.add_argument("--quality-metric", choices=QUALITY_METRICS, default="accuracy",
                   help="Quality metric: 'accuracy' (exact-match) or 'bertscore'.")
    p.add_argument("--bertscore-lang", default="en")
    p.add_argument("--auroc-threshold", type=float, default=0.5,
                   help="BERTScore binarization threshold for AUROC.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Batch size for generation (default 32).")
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--output", type=str, default=None,
                   help="Write result table to file.")
    # ── AttentionScore ECE collection flags ──
    p.add_argument("--full-logprobs", action="store_true", default=False,
                   help="Collect full-vocabulary log-probs for every generated token "
                        "(memory-heavy; not required for AttentionScore ECE).")
    p.add_argument("--collect-attention", action="store_true", default=False,
                   help="Collect attention maps via a separate forward pass "
                        "(required for AttentionScore ECE).")
    # ── Semantic Entropy ECE collection flags ──
    p.add_argument("--num-samples", type=int, default=1,
                   help="Number of sampled generations per input. Values > 1 enable "
                        "Semantic Entropy ECE (default: 1 = greedy only).")
    p.add_argument("--nli-model", type=str, default="microsoft/deberta-large-mnli",
                   help="NLI model for semantic clustering (default: "
                        "microsoft/deberta-large-mnli).")
    # ── selective metric computation flags ──
    p.add_argument("--attention-score", action="store_true", default=True,
                   help="Compute AttentionScore ECE (default: True).")
    p.add_argument("--no-attention-score", dest="attention_score", action="store_false",
                   help="Skip AttentionScore ECE computation.")
    p.add_argument("--prr", action="store_true", default=True,
                   help="Compute PRR metric (default: True).")
    p.add_argument("--no-prr", dest="prr", action="store_false",
                   help="Skip PRR metric computation.")
    p.add_argument("--auroc", action="store_true", default=True,
                   help="Compute AUROC metric (default: True).")
    p.add_argument("--no-auroc", dest="auroc", action="store_false",
                   help="Skip AUROC metric computation.")
    p.add_argument("--ece", action="store_true", default=True,
                   help="Compute ECE (Perplexity) metric (default: True).")
    p.add_argument("--no-ece", dest="ece", action="store_false",
                   help="Skip ECE (Perplexity) metric computation.")
    p.add_argument("--semantic-entropy", action="store_true", default=True,
                   help="Compute Semantic Entropy ECE (default: True).")
    p.add_argument("--no-semantic-entropy", dest="semantic_entropy", action="store_false",
                   help="Skip Semantic Entropy ECE computation.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── reproducibility ──
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Seed set to {args.seed}.", file=sys.stderr)

    # ── load configs from YAML files ──
    ds_cfg, ds_model_overrides = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model_config)
    prompt_cfg = load_prompt_config(args.prompt_config)
    runtime_cfg = load_runtime_config(args.runtime_config)

    # Dataset-level model overrides (e.g. per-dataset max_tokens)
    model_cfg.update(ds_model_overrides)

    # ── resolve final values: CLI overrides > config ──
    model_name = args.model if args.model else model_cfg["name"]
    dtype = args.dtype if args.dtype else model_cfg.get("dtype", "float16")
    max_tokens = args.max_tokens if args.max_tokens else int(model_cfg.get("max_tokens", 512))
    do_sample = args.do_sample if args.do_sample is not None else bool(model_cfg.get("do_sample", False))
    temperature = args.temperature if args.temperature is not None else float(model_cfg.get("temperature", 0.6))
    top_p = args.top_p if args.top_p is not None else float(model_cfg.get("top_p", 0.95))
    limit = args.limit if args.limit is not None else runtime_cfg.get("limit")
    prompt_template = prompt_cfg["template"]

    # ── load model ──
    print(f"Loading model {model_name} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        torch_dtype=resolve_dtype(dtype),
        device_map="auto",
    )
    if args.collect_attention:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        config.sliding_window = None
        load_kwargs["config"] = config
        load_kwargs["attn_implementation"] = "eager"
        # bfloat16 avoids the NaN issues that float16 has with attention output
        if load_kwargs["torch_dtype"] == torch.float16:
            print("NOTE: Switching to bfloat16 for reliable attention collection.",
                  file=sys.stderr)
            load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    print(f"Model loaded on {model.device}.", file=sys.stderr)

    # ── load dataset ──
    ds = load_dataset(ds_cfg["hf_path"], ds_cfg.get("hf_config"), split=ds_cfg["split"])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    print(f"Dataset {args.dataset}: {len(ds)} examples.", file=sys.stderr)

    # ── prepare tokenizer for batched left-padded generation ──
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    batch_size = args.batch_size
    want_attention_score = args.attention_score and args.collect_attention
    want_se = args.num_samples > 1

    if want_attention_score and not _ATTENTIONSCORE_AVAILABLE:
        print("WARNING: --collect-attention set but AttentionScore "
              "estimator could not be imported. "
              "ECE-AttentionScore will be None.", file=sys.stderr)
    if want_se and not _SE_AVAILABLE:
        print("WARNING: --num-samples > 1 set but SemanticEntropy estimator "
              "could not be imported. ECE-SemanticEntropy will be None.",
              file=sys.stderr)
    if want_se and not _DEBERTA_AVAILABLE:
        print("WARNING: --num-samples > 1 set but lm_polygraph.utils.deberta "
              "could not be imported. Semantic clustering will be skipped.",
              file=sys.stderr)

    # ── generate + collect ──
    preds: List[str] = []
    golds: List[str] = []
    log_likelihoods: List[List[float]] = []

    # AttentionScore-related accumulators (per example)
    all_greedy_log_probs: List[Optional[np.ndarray]] = []   # (seq, vocab)
    all_greedy_tokens: List[Optional[List[int]]] = []
    all_attention: List[Optional[np.ndarray]] = []

    # Semantic Entropy accumulators
    all_sample_texts: List[List[str]] = []
    all_sample_log_probs: List[List[float]] = []

    # pre-build prompts & golds
    all_prompts: List[str] = []
    all_golds: List[str] = []
    for row in ds:
        question = str(row.get(ds_cfg["question_col"], "") or "")
        all_prompts.append(prompt_template.format(question=question))
        all_golds.append(parse_gold_answer(ds_cfg, row))

    # ── greedy generation (+ optional full logprobs / attention) ──
    n_batches = math.ceil(len(all_prompts) / batch_size)
    print(f"Model loaded on {model.device}.", file=sys.stderr)
    for batch_idx in tqdm(range(n_batches), desc=f"Generating ({args.dataset})"):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(all_prompts))
        batch_prompts = all_prompts[start:end]

        batch_results = generate_batch(
            model, tokenizer, batch_prompts, max_tokens,
            do_sample, temperature, top_p,
            full_logprobs=args.full_logprobs,
            collect_attention=args.collect_attention,
        )

        for j, br in enumerate(batch_results):
            pred = extract_boxed_content(br.text) or ""
            preds.append(pred)
            golds.append(all_golds[start + j])
            log_likelihoods.append(br.log_probs)
            all_greedy_log_probs.append(br.full_log_probs)
            all_greedy_tokens.append(br.token_ids)
            all_attention.append(br.attention)

    # ── sampled generation (for Semantic Entropy) ──
    if want_se:
        se_temperature = temperature if temperature > 0 else 0.7
        print(f"Generating {args.num_samples} samples per input for "
              f"Semantic Entropy...", file=sys.stderr)
        se_sample_texts: List[List[str]] = [[] for _ in all_prompts]
        se_sample_lps: List[List[float]] = [[] for _ in all_prompts]
        for batch_idx in tqdm(range(n_batches), desc="Sampling"):
            start = batch_idx * batch_size
            end = min(start + batch_size, len(all_prompts))
            batch_prompts = all_prompts[start:end]
            s_texts, s_lps = generate_samples(
                model, tokenizer, batch_prompts, max_tokens,
                args.num_samples, se_temperature, top_p,
            )
            for j in range(len(batch_prompts)):
                se_sample_texts[start + j] = s_texts[j]
                se_sample_lps[start + j] = s_lps[j]
        all_sample_texts = se_sample_texts
        all_sample_log_probs = se_sample_lps

    # ── Compute AttentionScore layer before model deletion ──
    attention_score_layer = None
    if _ATTENTIONSCORE_AVAILABLE and want_attention_score:
        # We store exactly one attention layer in _attach_attention_maps,
        # therefore AttentionScore should read layer 0.
        attention_score_layer = 0

    # ── free GPU memory before BERTScore / NLI ──
    print("Generation done. Freeing GPU memory...", file=sys.stderr)
    del model
    torch.cuda.empty_cache()

    # ── BERTScore init (lazy) ──
    bert_scorer = None
    if args.quality_metric == "bertscore":
        print("Loading BERTScore model...", file=sys.stderr)
        bert_scorer = BertScoreMetric(lang=args.bertscore_lang)

    # ── build extra_stats for AttentionScore / Semantic Entropy ECE ──
    extra_stats: Dict[str, Any] = {}

    # AttentionScore stats
    # Collect data even if some examples are None; compute_metrics will handle gracefully
    if want_attention_score and any(x is not None for x in all_attention):
        extra_stats["greedy_tokens"] = [
            np.array(t, dtype=np.int64) if t is not None else None for t in all_greedy_tokens
        ]
        extra_stats["forwardpass_attention_weights"] = all_attention
        valid_count = sum(1 for x in all_attention if x is not None)
        print(f"AttentionScore ECE statistics collected ({valid_count}/{len(all_attention)} valid).", file=sys.stderr)
    elif want_attention_score:
        print("WARNING: AttentionScore statistics not collected "
              "(missing --collect-attention flag). "
              "ECE-AttentionScore will be None.", file=sys.stderr)
    
    # Semantic Entropy stats
    if want_se and all_sample_texts:
        extra_stats["sample_texts"] = all_sample_texts
        extra_stats["sample_log_probs"] = all_sample_log_probs
        # Compute semantic clustering via NLI
        if _DEBERTA_AVAILABLE:
            print("Loading NLI model for semantic clustering...", file=sys.stderr)
            try:
                nli = Deberta(deberta_path=args.nli_model, batch_size=10)
                print("Computing semantic classes...", file=sys.stderr)
                sem_classes = compute_semantic_classes_entail(
                    all_sample_texts, nli, nli_batch_size=10,
                )
                extra_stats["semantic_classes_entail"] = sem_classes
                print("Semantic Entropy ECE statistics collected.", file=sys.stderr)
                # free NLI model memory
                del nli
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"WARNING: semantic clustering failed: {e}", file=sys.stderr)
        else:
            print("WARNING: Deberta not available – skipping semantic "
                  "clustering. ECE-SemanticEntropy will be None.",
                  file=sys.stderr)

    # ── compute metrics ──
    print("Computing metrics...", file=sys.stderr)
    m = compute_metrics(
        preds, golds, log_likelihoods,
        args.quality_metric, bert_scorer, args.auroc_threshold,
        extra_stats=extra_stats if extra_stats else None,
        compute_attention_score=args.attention_score,
        attention_score_layer=attention_score_layer,
        compute_prr=args.prr,
        compute_auroc=args.auroc,
        compute_ece=args.ece,
        compute_semantic_entropy=args.semantic_entropy,
    )

    # ── build table ──
    d = args.digits
    headers = ["Model", "Dataset", "Quality", "N", "Accuracy", "MeanQuality",
               "PRR", "PRR_norm", "AUROC",
               "ECE_Perplexity", "ECE_AttentionScore", "ECE_SemEntropy"]
    rows = [[
        model_name, args.dataset, args.quality_metric, str(len(preds)),
        _fmt(m.get("accuracy"), d), _fmt(m.get("mean_quality"), d),
        _fmt(m.get("prr"), d), _fmt(m.get("prr_norm"), d), _fmt(m.get("auroc"), d),
        _fmt(m.get("ece_perplexity"), d),
        _fmt(m.get("ece_attention_score"), d),
        _fmt(m.get("ece_semantic_entropy"), d),
    ]]

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # ── print per-example summary ──
    n_correct = sum(1 for p, g in zip(preds, golds) if p.strip() == g.strip())
    print(f"\n  Examples: {len(preds)}, Correct (exact): {n_correct}", file=sys.stderr)
    print(f"  Accuracy: {m.get('accuracy', 0):.4f}", file=sys.stderr)
    print(f"  PRR:      {_fmt(m.get('prr'), 4)}", file=sys.stderr)
    print(f"  PRR_norm: {_fmt(m.get('prr_norm'), 4)}", file=sys.stderr)
    print(f"  AUROC:    {_fmt(m.get('auroc'), 4)}", file=sys.stderr)
    print(f"  ECE(Perplexity):      {_fmt(m.get('ece_perplexity'), 4)}", file=sys.stderr)
    print(f"  ECE(AttentionScore):           {_fmt(m.get('ece_attention_score'), 4)}", file=sys.stderr)
    print(f"  ECE(SemanticEntropy): {_fmt(m.get('ece_semantic_entropy'), 4)}", file=sys.stderr)
    print(file=sys.stderr)

    if args.output:
        from pathlib import Path
        Path(args.output).write_text(table + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(table)


if __name__ == "__main__":
    main()
