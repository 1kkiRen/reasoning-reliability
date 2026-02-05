"""
Transformers-based runner that mirrors runner-exp.py outputs.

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
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from hydra import compose, initialize
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def resolve_dtype(dtype_value: Optional[str]) -> torch.dtype:
    if not dtype_value:
        return torch.float16
    value = str(dtype_value).lower()
    if value in {"float16", "fp16", "half"}:
        return torch.float16
    if value in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if value in {"float32", "fp32"}:
        return torch.float32
    return torch.float16


def load_config(dataset_name: str) -> Dict[str, Any]:
    with initialize(version_base=None, config_path="."):
        cfg = compose(
            config_name="config",
            overrides=[f"+dataset={dataset_name}"],
        )
    return OmegaConf.to_container(cfg, resolve=True)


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


def _topk_from_logits(
    logits: torch.Tensor,
    tokenizer: Any,
    top_k: int,
) -> Tuple[List[Dict[str, Any]], float]:
    if logits.ndim != 1:
        logits = logits.view(-1)
    k = max(1, min(int(top_k), logits.numel()))
    values, indices = torch.topk(logits, k)
    logsumexp = torch.logsumexp(logits, dim=0)
    probs = torch.exp(values - logsumexp)
    topk: List[Dict[str, Any]] = []
    for prob, token_id in zip(probs.tolist(), indices.tolist()):
        try:
            token = tokenizer.convert_ids_to_tokens(int(token_id))
        except Exception:
            token = str(token_id)
        topk.append(
            {
                "token_id": int(token_id),
                "token": token,
                "prob": float(prob),
            }
        )
    return topk, float(logsumexp.item())


def generate_with_transformers(
    model: Any,
    tokenizer: Any,
    prompt: str,
    cfg: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    model_cfg = cfg["model"]
    do_sample = bool(model_cfg.get("do_sample", False))
    temperature = float(model_cfg.get("temperature", 0.0 if not do_sample else 0.6))
    top_p = float(model_cfg.get("top_p", 1.0 if not do_sample else 0.95))
    max_tokens = int(model_cfg.get("max_tokens", 256))
    top_k = int(model_cfg.get("top_logprobs", 20) or 20)

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
        )

    sequences = outputs.sequences
    scores = outputs.scores or []
    prompt_len = input_ids.shape[1]
    generated_ids = sequences[0][prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    steps: List[Dict[str, Any]] = []
    for step_idx, token_id in enumerate(generated_ids.tolist()):
        if step_idx < len(scores):
            step_logits = scores[step_idx].to(torch.float32).squeeze(0)
            topk, logsumexp = _topk_from_logits(step_logits, tokenizer, top_k)
            if 0 <= token_id < step_logits.numel():
                chosen_logit = float(step_logits[token_id])
                chosen_prob = float(torch.exp(torch.tensor(chosen_logit - logsumexp)).item())
            else:
                chosen_prob = 0.0
        else:
            topk = []
            chosen_prob = 0.0
        try:
            token = tokenizer.convert_ids_to_tokens(int(token_id))
        except Exception:
            token = str(token_id)
        steps.append(
            {
                "step": step_idx,
                "chosen_token_id": int(token_id),
                "chosen_token": token,
                "chosen_prob": chosen_prob,
                "topk": topk,
            }
        )

    return generated_text, steps


def run(cfg: Dict[str, Any]) -> Path:
    dataset_cfg_dict = dict(cfg["dataset"])
    model_overrides = dataset_cfg_dict.pop("model", None)
    if model_overrides:
        cfg["model"].update(model_overrides)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        trust_remote_code=True,
        torch_dtype=resolve_dtype(cfg["model"].get("dtype")),
        device_map="auto",
    )
    model.eval()

    dataset_cfg = DatasetConfig(**dataset_cfg_dict)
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

        generated_text, step_items = generate_with_transformers(
            model,
            tokenizer,
            prompt_text,
            cfg,
        )
        if not step_items:
            raise ValueError("No logprobs returned from transformers generate.")

        gold_answer, gold_solution, final_answer = parse_answers(
            dataset_cfg, row, generated_text
        )
        prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        generated_len = len(step_items)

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
            "steps": step_items,
        }
        table = pa.Table.from_pylist([record])
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transformers runner with top-k logprobs.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset to run (e.g. gsm8k or math500).",
    )
    parser.add_argument("--limit", type=int, default=10, help="Limit dataset rows.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Max tokens for inference.")
    parser.add_argument("--do_sample", type=str, default=None, help="Whether to sample (true/false).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.dataset)
    if args.limit is not None:
        cfg["runtime"]["limit"] = args.limit
    if args.max_tokens is not None:
        cfg["model"]["max_tokens"] = args.max_tokens
    if args.do_sample is not None:
        cfg["model"]["do_sample"] = args.do_sample.lower() == "true"

    output_path = run(cfg)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
