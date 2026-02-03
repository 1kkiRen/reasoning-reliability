"""
Collect full per-step logprob vectors from a vLLM engine.

Kaggle-friendly version with configs embedded in this file.

Outputs Parquet with fields:
dataset, idx, question, gold_answer, gold_solution, model_name, decoding,
prompt, prompt_text, model_generated_text, final_answer, prompt_len,
generated_len, steps
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


CONFIG_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "model": {
        "name": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "max_tokens": 512,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_logprobs": 20,
        "do_sample": False,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "dtype": "float16",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.90,
    },
    "server": {
        "base_url": "http://0.0.0.0:5042/v1",
        "api_key": "token-abc123",
        "supports_logprobs": True,
        "use_chat": False,
    },
    "prompt": {
        "name": "qwen_math",
        "template": (
            "You are an expert mathematitian. Solve the following math problem step by step. "
            "Conclude the answer by putting your final answer within \\boxed\\.\n\n"
            "Problem: {question}"
        ),
    },
    "runtime": {
        "output_dir": "results",
        "experiment_name": None,
        "seed": 42,
        "run_id": None,
        "limit": None,
    },
    "datasets": {
        "gsm8k": {
            "name": "gsm8k",
            "hf_path": "openai/gsm8k",
            "hf_config": "main",
            "split": "test",
            "question_col": "question",
            "answer_col": "answer",
            "solution_col": None,
        },
        "math500": {
            "name": "math500",
            "hf_path": "HuggingFaceH4/MATH-500",
            "hf_config": None,
            "split": "test",
            "question_col": "problem",
            "answer_col": "answer",
            "solution_col": "solution",
        },
    },
}


@dataclass
class DatasetConfig:
    name: str
    hf_path: str
    split: str
    question_col: str
    answer_col: str
    hf_config: Optional[str] = None
    solution_col: Optional[str] = None


def build_prompt(template: str, question: str) -> str:
    return template.format(question=question)


def extract_gsm8k_gold_answer(solution: str) -> str:
    if "####" in solution:
        return solution.split("####")[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    return lines[-1] if lines else ""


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


def parse_answers(
    dataset_cfg: DatasetConfig, row: Dict[str, Any], generated_text: str
) -> Tuple[str, str, str]:
    if dataset_cfg.solution_col:
        gold_solution = str(row.get(dataset_cfg.solution_col, "") or "")
        gold_answer = str(row.get(dataset_cfg.answer_col, "") or "")
    else:
        gold_solution = str(row.get(dataset_cfg.answer_col, "") or "")
        gold_answer = extract_gsm8k_gold_answer(gold_solution)

    final_answer = extract_boxed_content(generated_text) or ""
    return gold_answer, gold_solution, final_answer


def build_llm(cfg: Dict[str, Any]) -> LLM:
    model_cfg = cfg["model"]
    return LLM(
        model=model_cfg["name"],
        dtype=model_cfg.get("dtype", "float16"),
        max_model_len=model_cfg.get("max_model_len", 2048),
        gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.90),
    )


def generate_with_vllm(
    llm: LLM,
    tokenizer: Any,
    prompt: str,
    cfg: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    model_cfg = cfg["model"]
    if model_cfg["do_sample"]:
        temperature = model_cfg["temperature"]
        top_p = model_cfg["top_p"]
    else:
        temperature = 0.0
        top_p = 1.0

    requested_logprobs = model_cfg.get("top_logprobs", -1)
    logprobs = None if requested_logprobs is not None and requested_logprobs < 0 else requested_logprobs
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=model_cfg["max_tokens"],
        logprobs=logprobs,
        seed=cfg["runtime"]["seed"],
    )

    outputs = llm.generate([prompt], sampling_params)
    if not outputs or not outputs[0].outputs:
        raise ValueError("No outputs returned from vLLM engine.")
    output = outputs[0].outputs[0]
    text = output.text
    token_ids = output.token_ids
    logprobs = output.logprobs or []
    logits = getattr(output, "logits", None)

    steps: List[Dict[str, Any]] = []
    for idx, token_id in enumerate(token_ids):
        step_logprobs = logprobs[idx] if idx < len(logprobs) else None
        if logits is not None and idx < len(logits):
            logprob_vector = logits[idx]
            top_logprobs = logprob_vector
        elif step_logprobs is None:
            top_logprobs = None
        else:
            top_logprobs = {
                int(tok_id): float(lp.logprob)
                for tok_id, lp in step_logprobs.items()
            }
        steps.append(
            {
                "token": tokenizer.convert_ids_to_tokens(int(token_id)),
                "token_id": int(token_id),
                "logprob": None,
                "top_logprobs": top_logprobs,
                "logprob_vector": top_logprobs if logits is not None else None,
            }
        )

    if not text:
        text = "".join(str(item.get("token", "") or "") for item in steps)
    return text, steps


def token_id_from_token_text(token: str) -> Optional[int]:
    prefix = "token_id:"
    if token.startswith(prefix):
        suffix = token[len(prefix) :].strip()
        if suffix.isdigit():
            return int(suffix)
    return None


def resolve_token_id(tokenizer: Any, token: str, token_id: Optional[int]) -> int:
    if token_id is not None:
        try:
            return int(token_id)
        except Exception:
            pass
    token_id_from_text = token_id_from_token_text(token)
    if token_id_from_text is not None:
        return token_id_from_text
    resolved = tokenizer.convert_tokens_to_ids(token)
    if resolved is None or resolved == getattr(tokenizer, "unk_token_id", None):
        try:
            enc = tokenizer.encode(token, add_special_tokens=False)
            if len(enc) == 1:
                return int(enc[0])
        except Exception:
            pass
    unk = getattr(tokenizer, "unk_token_id", None)
    return int(unk) if unk is not None else -1


def _ids_and_logprobs_from_mapping(
    mapping: Dict[Any, Any], tokenizer: Any
) -> Tuple[List[int], List[float]]:
    ids: List[int] = []
    vals: List[float] = []
    for key, value in mapping.items():
        token_id: Optional[int] = None
        if isinstance(key, (int, float)):
            token_id = int(key)
        else:
            key_str = str(key)
            if key_str.isdigit():
                token_id = int(key_str)
        if token_id is None:
            token_id = resolve_token_id(tokenizer, str(key), None)
        ids.append(token_id)
        vals.append(float(value))
    return ids, vals


def _ids_and_logprobs_from_list(
    entries: Iterable[Dict[str, Any]], tokenizer: Any
) -> Tuple[List[int], List[float]]:
    ids: List[int] = []
    vals: List[float] = []
    for entry in entries:
        token_id = entry.get("token_id")
        token_id = resolve_token_id(tokenizer, str(entry.get("token", "")), token_id)
        ids.append(token_id)
        vals.append(float(entry.get("logprob", 0.0)))
    return ids, vals


def build_logprob_vector(source: Any, tokenizer: Any) -> Tuple[torch.Tensor, bool]:
    vocab_size = len(tokenizer)
    if isinstance(source, (list, tuple)) and source and isinstance(source[0], (float, int)):
        tensor = torch.tensor(source, dtype=torch.float32)
        if tensor.numel() != vocab_size:
            raise ValueError(
                f"Expected {vocab_size} logprobs but got {tensor.numel()}."
            )
        return tensor, True
    if isinstance(source, dict):
        ids, vals = _ids_and_logprobs_from_mapping(source, tokenizer)
    elif isinstance(source, list):
        ids, vals = _ids_and_logprobs_from_list(source, tokenizer)
    else:
        raise ValueError("Unsupported logprobs format; expected list or dict.")

    is_full = len(ids) == vocab_size
    logprob_vec = torch.full((vocab_size,), float("-inf"), dtype=torch.float32)
    idx_tensor = torch.tensor(ids, dtype=torch.long)
    val_tensor = torch.tensor(vals, dtype=torch.float32)
    logprob_vec.index_copy_(0, idx_tensor, val_tensor)
    return logprob_vec, is_full


def build_step_records(step_items: List[Dict[str, Any]], tokenizer: Any) -> List[Dict[str, Any]]:
    step_records: List[Dict[str, Any]] = []
    for step_idx, step in enumerate(step_items):
        token_str = str(step.get("token", "") or "")
        chosen_id = resolve_token_id(tokenizer, token_str, step.get("token_id"))
        logprob_source = step.get("logprob_vector") or step.get("top_logprobs")
        if logprob_source is None:
            raise ValueError("Missing full logprobs for step; check config.")
        logprob_vec, is_full = build_logprob_vector(logprob_source, tokenizer)
        if is_full:
            probs = torch.softmax(logprob_vec, dim=0)
        else:
            probs = torch.exp(logprob_vec)
        chosen_prob = float(probs[chosen_id]) if 0 <= chosen_id < probs.numel() else 0.0
        try:
            chosen_token = tokenizer.convert_ids_to_tokens(int(chosen_id))
        except Exception:
            chosen_token = token_str
        step_records.append(
            {
                "step": step_idx,
                "chosen_token_id": chosen_id,
                "chosen_token": chosen_token,
                "chosen_prob": chosen_prob,
                "probs": probs.cpu().tolist(),
            }
        )
    return step_records


def build_output_path(
    output_dir: Path,
    run_id: str,
    dataset_name: str,
    model_name: str,
    experiment_name: Optional[str],
) -> Path:
    safe_model = model_name.replace("/", "_")
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    prefix = f"{experiment_name}_" if experiment_name else ""
    filename = f"{prefix}{dataset_name}_{safe_model}_{timestamp}.parquet"
    return output_dir / run_id / dataset_name / filename


def load_rows(cfg: DatasetConfig, limit: Optional[int]):
    dataset = load_dataset(cfg.hf_path, cfg.hf_config, split=cfg.split)
    if limit is not None:
        dataset = dataset.select(range(limit))
    return dataset


def build_config(dataset_name: str) -> Dict[str, Any]:
    if dataset_name not in CONFIG_DEFAULTS["datasets"]:
        raise ValueError(f"Unknown dataset '{dataset_name}'.")
    cfg = {
        "model": dict(CONFIG_DEFAULTS["model"]),
        "server": dict(CONFIG_DEFAULTS["server"]),
        "prompt": dict(CONFIG_DEFAULTS["prompt"]),
        "runtime": dict(CONFIG_DEFAULTS["runtime"]),
        "dataset": dict(CONFIG_DEFAULTS["datasets"][dataset_name]),
    }
    return cfg


def run(cfg: Dict[str, Any]) -> Path:
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"], trust_remote_code=True)
    llm = build_llm(cfg)
    dataset_cfg = DatasetConfig(**cfg["dataset"])

    run_id = cfg["runtime"]["run_id"] or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(cfg["runtime"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = build_output_path(
        output_dir=output_dir,
        run_id=run_id,
        dataset_name=dataset_cfg.name,
        model_name=cfg["model"]["name"],
        experiment_name=cfg["runtime"]["experiment_name"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    decoding = {
        "temperature": cfg["model"]["temperature"],
        "top_p": cfg["model"]["top_p"],
        "top_logprobs": cfg["model"]["top_logprobs"],
        "max_tokens": cfg["model"]["max_tokens"],
        "use_chat": cfg["server"]["use_chat"],
        "do_sample": cfg["model"]["do_sample"],
    }

    rows = load_rows(dataset_cfg, cfg["runtime"]["limit"])
    total = len(rows)
    writer: Optional[pq.ParquetWriter] = None
    for idx, row in tqdm(
        enumerate(rows),
        total=total,
        desc=f"Generating {dataset_cfg.name}",
    ):
        question = str(row.get(dataset_cfg.question_col, "") or "")
        prompt_text = build_prompt(cfg["prompt"]["template"], question)

        generated_text, step_items = generate_with_vllm(
            llm,
            tokenizer,
            prompt_text,
            cfg,
        )
        if not step_items:
            raise ValueError("No logprobs returned from vLLM engine.")

        step_records = build_step_records(step_items, tokenizer)
        gold_answer, gold_solution, final_answer = parse_answers(
            dataset_cfg, row, generated_text
        )
        prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        generated_len = len(step_records)

        record = {
            "dataset": dataset_cfg.name,
            "idx": idx,
            "question": question,
            "gold_answer": gold_answer,
            "gold_solution": gold_solution,
            "model_name": cfg["model"]["name"],
            "decoding": decoding,
            "prompt": cfg["prompt"]["template"],
            "prompt_text": prompt_text,
            "model_generated_text": generated_text,
            "final_answer": final_answer,
            "prompt_len": prompt_len,
            "generated_len": generated_len,
            "steps": step_records,
        }
        table = pa.Table.from_pylist([record])
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect full per-step logprobs and save to JSONL.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gsm8k",
        choices=sorted(CONFIG_DEFAULTS["datasets"].keys()),
        help="Dataset to run.",
    )
    parser.add_argument("--limit", type=int, default=10, help="Limit dataset rows.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Max tokens for inference.")
    parser.add_argument("--do_sample", type=str, default=None, help="Whether to sample (true/false).")
    parser.add_argument("--base_url", type=str, default=None, help="vLLM base URL (unused).")
    parser.add_argument("--api_key", type=str, default=None, help="API key for vLLM (unused).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(args.dataset)
    if args.limit is not None:
        cfg["runtime"]["limit"] = args.limit
    if args.max_tokens is not None:
        cfg["model"]["max_tokens"] = args.max_tokens
    if args.do_sample is not None:
        cfg["model"]["do_sample"] = args.do_sample.lower() == "true"
    if args.base_url is not None:
        cfg["server"]["base_url"] = args.base_url
    if args.api_key is not None:
        cfg["server"]["api_key"] = args.api_key

    output_path = run(cfg)
    print(f"Saved: {output_path}")

'''
if __name__ == "__main__":
    main()
'''
#cfg = build_config("gsm8k")
#cfg["runtime"]["limit"] = 10
#run(cfg)

#cfg = build_config("math500")
#cfg["runtime"]["limit"] = 10
#run(cfg)
