#!/usr/bin/env python3
"""Translate configured math datasets into Russian with a local LLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml
from tqdm import tqdm

from src.answer_utils import parse_gold_answer
from src.config_loader import load_dataset_config, load_model_config

if TYPE_CHECKING:
    from datasets import Dataset


DEFAULT_DATASETS = ("putnam_axiom_v1", "putnam_axiom_v2", "omnimath")
DEFAULT_TRANSLATION_MODEL = "Qwen/Qwen3.6-27B"
DEFAULT_MAX_PLACEHOLDER_REPAIR = 2
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
EN_WORD_RE = re.compile(r"[A-Za-z]{3,}")
COMMAND_RE = re.compile(r"\\[A-Za-z]+\*?")
PLACEHOLDER_RE = re.compile(r"\[\[\s*MATH[_\s-]*(\d{4})\s*\]\]", re.IGNORECASE)
CANONICAL_PLACEHOLDER_RE = re.compile(r"(\[\[MATH_\d{4}\]\])")
FRAGMENT_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
THINK_BLOCK_RE = re.compile(r"(?is)^\s*<think>.*?</think>\s*")


class TranslationValidationError(ValueError):
    """Raised when an LLM translation does not pass preservation checks."""


@dataclass(frozen=True)
class TranslationTask:
    key: str
    dataset_name: str
    split: str
    row_idx: int
    column: str
    source_text: str
    masked_text: str
    placeholders: Dict[str, str]
    source_sha256: str


class JsonlTranslationCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: Dict[str, Dict[str, Any]] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        logging.warning("Skipping malformed cache line %s:%d", path, line_no)
                        continue
                    key = record.get("key")
                    translation = record.get("translation")
                    if isinstance(key, str) and isinstance(translation, str):
                        self.records[key] = record

    def get(self, key: str) -> Optional[str]:
        record = self.records.get(key)
        if not record:
            return None
        return str(record["translation"])

    def append_many(self, records: Sequence[Dict[str, Any]]) -> None:
        if not records:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.records[str(record["key"])] = dict(record)


def _find_unescaped(text: str, needle: str, start: int) -> int:
    pos = start
    while True:
        idx = text.find(needle, pos)
        if idx < 0:
            return -1
        if idx == 0 or text[idx - 1] != "\\":
            return idx
        pos = idx + len(needle)


def _consume_balanced(text: str, start: int, open_char: str, close_char: str) -> int:
    depth = 0
    pos = start
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return start + 1


def _inside_spans(pos: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in spans)


def _consume_latex_command(text: str, start: int) -> int:
    match = COMMAND_RE.match(text, start)
    if not match:
        return start + 1
    end = match.end()
    while end < len(text):
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor < len(text) and text[cursor] == "[":
            end = _consume_balanced(text, cursor, "[", "]")
            continue
        if cursor < len(text) and text[cursor] == "{":
            end = _consume_balanced(text, cursor, "{", "}")
            continue
        break
    return end


def _collect_math_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    pos = 0
    while pos < len(text):
        if text.startswith("$$", pos):
            end = _find_unescaped(text, "$$", pos + 2)
            if end >= 0:
                spans.append((pos, end + 2))
                pos = end + 2
                continue
        if text[pos] == "$":
            end = _find_unescaped(text, "$", pos + 1)
            if end >= 0:
                spans.append((pos, end + 1))
                pos = end + 1
                continue
        if text.startswith(r"\[", pos):
            end = text.find(r"\]", pos + 2)
            if end >= 0:
                spans.append((pos, end + 2))
                pos = end + 2
                continue
        if text.startswith(r"\(", pos):
            end = text.find(r"\)", pos + 2)
            if end >= 0:
                spans.append((pos, end + 2))
                pos = end + 2
                continue
        if text.startswith(r"\begin{", pos):
            env_start = pos + len(r"\begin{")
            env_end = text.find("}", env_start)
            if env_end >= 0:
                env_name = text[env_start:env_end]
                end_token = rf"\end{{{env_name}}}"
                end = text.find(end_token, env_end + 1)
                if end >= 0:
                    spans.append((pos, end + len(end_token)))
                    pos = end + len(end_token)
                    continue
        pos += 1

    for match in COMMAND_RE.finditer(text):
        if _inside_spans(match.start(), spans):
            continue
        spans.append((match.start(), _consume_latex_command(text, match.start())))

    return _merge_spans(spans)


def _merge_spans(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def mask_math_fragments(text: str) -> Tuple[str, Dict[str, str]]:
    placeholders: Dict[str, str] = {}
    spans = _collect_math_spans(text)
    if not spans:
        return text, placeholders

    parts: List[str] = []
    cursor = 0
    for start, end in spans:
        placeholder = f"[[MATH_{len(placeholders):04d}]]"
        parts.append(text[cursor:start])
        parts.append(placeholder)
        placeholders[placeholder] = text[start:end]
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), placeholders


def _clean_translation_output(text: str) -> str:
    cleaned = text.strip()
    cleaned = THINK_BLOCK_RE.sub("", cleaned).strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    for prefix in ("Перевод:", "Russian translation:", "Translation:"):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()
    return cleaned


def _canonicalize_placeholders(text: str) -> str:
    return PLACEHOLDER_RE.sub(lambda match: f"[[MATH_{match.group(1)}]]", text)


def _split_outer_whitespace(text: str) -> Tuple[str, str, str]:
    leading_len = len(text) - len(text.lstrip())
    trailing_len = len(text) - len(text.rstrip())
    leading = text[:leading_len]
    trailing = text[len(text) - trailing_len:] if trailing_len else ""
    core_end = len(text) - trailing_len if trailing_len else len(text)
    return leading, text[leading_len:core_end], trailing


def _insert_after(text: str, marker: str, insertion: str) -> str:
    idx = text.rfind(marker)
    if idx < 0:
        return text + " " + insertion
    insert_at = idx + len(marker)
    separator = "" if insert_at < len(text) and text[insert_at].isspace() else " "
    return text[:insert_at] + separator + insertion + text[insert_at:]


def _insert_before(text: str, marker: str, insertion: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        return text + " " + insertion
    before = "" if idx > 0 and text[idx - 1].isspace() else " "
    after = "" if idx < len(text) and text[idx].isspace() else " "
    return text[:idx] + before + insertion + after + text[idx:]


def _repair_missing_placeholders(
    text: str,
    ordered_placeholders: Sequence[str],
    missing: Sequence[str],
) -> str:
    repaired = text
    for placeholder in missing:
        pos = ordered_placeholders.index(placeholder)
        prev_present = next(
            (candidate for candidate in reversed(ordered_placeholders[:pos]) if candidate in repaired),
            None,
        )
        next_present = next(
            (candidate for candidate in ordered_placeholders[pos + 1:] if candidate in repaired),
            None,
        )
        if prev_present and next_present:
            repaired = _insert_before(repaired, next_present, placeholder)
        elif prev_present:
            repaired = _insert_after(repaired, prev_present, placeholder)
        elif next_present:
            repaired = _insert_before(repaired, next_present, placeholder)
        else:
            repaired = repaired.rstrip() + " " + placeholder
    return repaired


def restore_placeholders(
    text: str,
    placeholders: Dict[str, str],
    *,
    max_repair: int = DEFAULT_MAX_PLACEHOLDER_REPAIR,
) -> str:
    restored = _canonicalize_placeholders(text)
    ordered_placeholders = list(placeholders.keys())
    missing = [placeholder for placeholder in ordered_placeholders if placeholder not in restored]
    if missing:
        if len(missing) > max_repair:
            raise TranslationValidationError("missing placeholders: " + ", ".join(missing[:5]))
        logging.warning("Repairing missing placeholders: %s", ", ".join(missing))
        restored = _repair_missing_placeholders(restored, ordered_placeholders, missing)

    for placeholder, value in placeholders.items():
        restored = restored.replace(placeholder, value)
    return restored.strip()


def _needs_russian(masked_source: str) -> bool:
    without_placeholders = re.sub(r"\[\[MATH_\d{4}\]\]", " ", masked_source)
    return len(EN_WORD_RE.findall(without_placeholders)) >= 3


def finalize_translation(task: TranslationTask, generated_text: str) -> str:
    cleaned = _clean_translation_output(generated_text)
    if not cleaned:
        raise TranslationValidationError("empty translation")
    restored = restore_placeholders(cleaned, task.placeholders)
    if _needs_russian(task.masked_text) and not CYRILLIC_RE.search(restored):
        raise TranslationValidationError("translation does not contain Cyrillic text")
    return restored


class VllmTranslator:
    def __init__(
        self,
        *,
        model_name: str,
        llm: Any,
        tokenizer: Any,
        sampling_params: Any,
    ) -> None:
        self.model_name = model_name
        self.llm = llm
        self.tokenizer = tokenizer
        self.sampling_params = sampling_params

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "VllmTranslator":
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is required for dataset translation. Install `vllm` in this environment "
                "or run inside a devcontainer image that includes it."
            ) from exc

        if args.model:
            model_name = args.model
        elif args.model_config:
            model_name = load_model_config(args.model_config)["name"]
        else:
            model_name = DEFAULT_TRANSLATION_MODEL

        tensor_parallel_size = args.tensor_parallel_size or _visible_gpu_count(default=1)

        llm_kwargs: Dict[str, Any] = {
            "model": model_name,
            "trust_remote_code": True,
            "dtype": args.dtype,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        }
        if args.max_model_len:
            llm_kwargs["max_model_len"] = args.max_model_len
        if args.download_dir:
            llm_kwargs["download_dir"] = args.download_dir

        logging.info(
            "Loading translation model with vLLM: %s (tensor_parallel_size=%d)",
            model_name,
            tensor_parallel_size,
        )
        llm = LLM(**llm_kwargs)
        tokenizer = llm.get_tokenizer()
        sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
        return cls(model_name=model_name, llm=llm, tokenizer=tokenizer, sampling_params=sampling_params)

    def _messages(self, masked_text: str, strict: bool) -> List[Dict[str, str]]:
        system = (
            "You are a professional Russian translator for advanced mathematics datasets. "
            "Translate only natural-language English into fluent Russian. Preserve every "
            "formula placeholder such as [[MATH_0000]], every number, variable name, option "
            "label, and line break that matters for the problem statement. Do not solve, "
            "simplify, add explanations, or wrap the answer in quotes. Return only the translation."
        )
        user = (
            "Translate this dataset field from English into Russian.\n\n"
            "Rules:\n"
            "- Keep placeholders like [[MATH_0000]] byte-for-byte unchanged.\n"
            "- Preserve mathematical notation, references, numbering, and formatting.\n"
            "- Translate theorem/problem/solution prose naturally for a Russian math audience.\n"
            "- Return only the translated field.\n\n"
            "Text:\n"
            f"{masked_text}"
        )
        placeholders = re.findall(r"\[\[MATH_\d{4}\]\]", _canonicalize_placeholders(masked_text))
        if placeholders:
            user += "\n\nRequired placeholders to preserve exactly:\n" + " ".join(placeholders)
        if strict:
            user = (
                "The previous attempt failed validation because it changed a placeholder or did not translate. "
                "Try again and obey the preservation rules exactly.\n\n" + user
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _format_prompt(self, masked_text: str, strict: bool) -> str:
        messages = self._messages(masked_text, strict)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return messages[0]["content"] + "\n\n" + messages[1]["content"] + "\n\nRussian:"

    def _fragment_messages(self, text: str) -> List[Dict[str, str]]:
        system = (
            "You are a professional Russian translator for advanced mathematics. "
            "Translate short English prose fragments into fluent Russian. The fragment may be "
            "adjacent to formulas that are not shown. Preserve punctuation and do not add formulas, "
            "placeholders, explanations, or quotes. Return only the translated fragment."
        )
        user = "Translate this text fragment into Russian:\n" + text
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _format_fragment_prompt(self, text: str) -> str:
        messages = self._fragment_messages(text)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return messages[0]["content"] + "\n\n" + messages[1]["content"] + "\n\nRussian:"

    def generate(self, masked_texts: Sequence[str], *, strict: bool = False) -> List[str]:
        prompts = [self._format_prompt(text, strict) for text in masked_texts]
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)
        return [item.outputs[0].text if item.outputs else "" for item in outputs]

    def generate_text_fragments(self, texts: Sequence[str]) -> List[str]:
        prompts = [self._format_fragment_prompt(text) for text in texts]
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)
        return [_clean_translation_output(item.outputs[0].text if item.outputs else "") for item in outputs]


def _visible_gpu_count(default: int = 1) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return default
    devices = [item.strip() for item in visible.split(",") if item.strip() and item.strip() != "-1"]
    return max(len(devices), default)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate selected project dataset configs into Russian local DatasetDict artifacts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), help="Source dataset config names.")
    parser.add_argument("--model-config", default=None, help="Optional model config for the translator LLM.")
    parser.add_argument("--model", default=None, help=f"Translator model name/path; default: {DEFAULT_TRANSLATION_MODEL}.")
    parser.add_argument("--dtype", default="auto", help="vLLM dtype: auto / float16 / bfloat16 / float32.")
    parser.add_argument("--tensor-parallel-size", type=int, default=None, help="vLLM tensor parallel size; defaults to visible GPU count.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM GPU memory utilization.")
    parser.add_argument("--max-model-len", type=int, default=32768, help="Optional vLLM max_model_len override.")
    parser.add_argument("--download-dir", default=None, help="Optional vLLM download directory.")
    parser.add_argument("--output-root", default="data/translated", help="Root directory for translated datasets.")
    parser.add_argument("--cache-dir", default=None, help="JSONL cache directory; defaults to <output-root>/.cache.")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of fields translated per model batch.")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="Generation budget per translated field.")
    parser.add_argument("--retries", type=int, default=2, help="Single-item retry attempts after validation failure.")
    parser.add_argument("--limit", type=int, default=None, help="Translate only first N rows per dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing translated dataset directories.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip datasets whose output directory already exists.")
    parser.add_argument("--translate-solution", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--extra-columns", nargs="*", default=[], help="Additional columns to translate.")
    parser.add_argument("--write-configs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def _source_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key(dataset_name: str, split: str, row_idx: int, column: str, source_text: str) -> Tuple[str, str]:
    digest = _source_sha(source_text)
    key = f"{dataset_name}:{split}:{row_idx}:{column}:{digest[:16]}"
    return key, digest


def _translation_columns(ds_cfg: Dict[str, Any], dataset_columns: Sequence[str], args: argparse.Namespace) -> List[str]:
    candidates: List[Optional[str]] = [ds_cfg.get("question_col"), ds_cfg.get("input_col")]
    if args.translate_solution:
        candidates.append(ds_cfg.get("solution_col"))
    candidates.extend(args.extra_columns)

    columns: List[str] = []
    for column in candidates:
        if not column or column in columns:
            continue
        if column not in dataset_columns:
            raise KeyError(f"Column '{column}' is absent from dataset columns: {list(dataset_columns)}")
        columns.append(str(column))
    return columns


def _iter_chunks(items: Sequence[TranslationTask], size: int) -> Iterable[Sequence[TranslationTask]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _cache_record(task: TranslationTask, translation: str, model_name: str) -> Dict[str, Any]:
    return {
        "key": task.key,
        "dataset": task.dataset_name,
        "split": task.split,
        "row_idx": task.row_idx,
        "column": task.column,
        "source_sha256": task.source_sha256,
        "translation": translation,
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _should_translate_fragment(text: str) -> bool:
    return bool(FRAGMENT_EN_WORD_RE.search(text))


def translate_task_by_fragments(translator: VllmTranslator, task: TranslationTask) -> str:
    """Translate only text fragments and keep every formula placeholder in place."""
    pieces = CANONICAL_PLACEHOLDER_RE.split(_canonicalize_placeholders(task.masked_text))
    pending_fragments: List[str] = []
    pending_meta: List[Tuple[int, str, str, str]] = []
    rebuilt = list(pieces)

    for idx, piece in enumerate(pieces):
        if not piece or CANONICAL_PLACEHOLDER_RE.fullmatch(piece):
            continue
        leading, core, trailing = _split_outer_whitespace(piece)
        if not core or not _should_translate_fragment(core):
            continue
        pending_meta.append((idx, leading, core, trailing))
        pending_fragments.append(core)

    if pending_fragments:
        translated_fragments = translator.generate_text_fragments(pending_fragments)
        if len(translated_fragments) != len(pending_fragments):
            raise TranslationValidationError("fragment fallback returned an unexpected number of translations")
        for (idx, leading, core, trailing), translated in zip(pending_meta, translated_fragments):
            rebuilt[idx] = leading + (translated or core) + trailing

    reconstructed = "".join(str(piece) for piece in rebuilt)
    return finalize_translation(task, reconstructed)


def translate_pending_tasks(
    *,
    translator: VllmTranslator,
    tasks: Sequence[TranslationTask],
    cache: JsonlTranslationCache,
    batch_size: int,
    retries: int,
) -> None:
    pending = [task for task in tasks if cache.get(task.key) is None]
    if not pending:
        logging.info("All %d field translations are already cached.", len(tasks))
        return

    progress = tqdm(total=len(pending), desc="Translating fields")
    for batch in _iter_chunks(pending, max(1, batch_size)):
        generated = translator.generate([task.masked_text for task in batch])
        records: List[Dict[str, Any]] = []
        failed: List[Tuple[TranslationTask, str]] = []

        for task, text in zip(batch, generated):
            try:
                translation = finalize_translation(task, text)
            except TranslationValidationError as exc:
                failed.append((task, str(exc)))
                continue
            records.append(_cache_record(task, translation, translator.model_name))

        cache.append_many(records)
        progress.update(len(records))

        for task, reason in failed:
            last_error = reason
            for _ in range(retries):
                retry_text = translator.generate([task.masked_text], strict=True)[0]
                try:
                    translation = finalize_translation(task, retry_text)
                except TranslationValidationError as exc:
                    last_error = str(exc)
                    continue
                cache.append_many([_cache_record(task, translation, translator.model_name)])
                progress.update(1)
                break
            else:
                logging.warning(
                    "Whole-field translation failed for %s[%d].%s (%s). Falling back to fragment translation.",
                    task.dataset_name,
                    task.row_idx,
                    task.column,
                    last_error,
                )
                try:
                    translation = translate_task_by_fragments(translator, task)
                except TranslationValidationError as exc:
                    progress.close()
                    raise RuntimeError(
                        f"Translation failed validation for {task.dataset_name}[{task.row_idx}]."
                        f"{task.column}: {last_error}; fragment fallback failed: {exc}"
                    ) from exc
                cache.append_many([_cache_record(task, translation, translator.model_name)])
                progress.update(1)
    progress.close()


def build_tasks_and_rows(
    *,
    dataset_name: str,
    split: str,
    ds_cfg: Dict[str, Any],
    dataset: "Dataset",
    translation_columns: Sequence[str],
) -> Tuple[List[TranslationTask], List[Dict[str, Any]]]:
    tasks: List[TranslationTask] = []
    rows: List[Dict[str, Any]] = []

    for row_idx, row in enumerate(dataset):
        row_dict = dict(row)
        row_dict["answer"] = parse_gold_answer(ds_cfg, row_dict)

        for column in translation_columns:
            source_text = str(row_dict.get(column, "") or "")
            row_dict[f"source__{column}"] = source_text
            if not source_text.strip():
                continue
            masked_text, placeholders = mask_math_fragments(source_text)
            key, digest = _cache_key(dataset_name, split, row_idx, column, source_text)
            tasks.append(
                TranslationTask(
                    key=key,
                    dataset_name=dataset_name,
                    split=split,
                    row_idx=row_idx,
                    column=column,
                    source_text=source_text,
                    masked_text=masked_text,
                    placeholders=placeholders,
                    source_sha256=digest,
                )
            )
        rows.append(row_dict)

    return tasks, rows


def apply_cached_translations(
    *,
    rows: List[Dict[str, Any]],
    tasks: Sequence[TranslationTask],
    cache: JsonlTranslationCache,
) -> None:
    by_position = {(task.row_idx, task.column): task for task in tasks}
    for (row_idx, column), task in by_position.items():
        translation = cache.get(task.key)
        if translation is None:
            raise KeyError(f"Missing cached translation for {task.key}")
        rows[row_idx][column] = translation


def write_dataset_config(
    *,
    source_name: str,
    ru_name: str,
    output_path: Path,
    ds_cfg: Dict[str, Any],
    model_overrides: Dict[str, Any],
) -> None:
    try:
        rel_disk_path = output_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_disk_path = str(output_path)
    cfg: Dict[str, Any] = {
        "name": ru_name,
        "load_from_disk": True,
        "disk_path": rel_disk_path,
    }
    for key in ("split", "question_col", "input_col", "answer_col", "solution_col", "gold_col", "gold_parser"):
        value = ds_cfg.get(key)
        if value is not None:
            cfg[key] = value
    cfg["source_dataset"] = source_name
    if model_overrides:
        cfg["model"] = model_overrides

    config_path = REPO_ROOT / "configs" / "dataset" / f"{ru_name}.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    logging.info("Dataset config written: %s", config_path.relative_to(REPO_ROOT))


def write_manifest(
    *,
    output_path: Path,
    ru_name: str,
    source_name: str,
    ds_cfg: Dict[str, Any],
    translation_columns: Sequence[str],
    translator: VllmTranslator,
    rows_count: int,
) -> None:
    manifest = {
        "name": ru_name,
        "source_dataset": source_name,
        "source_hf_path": ds_cfg.get("hf_path"),
        "source_split": ds_cfg.get("split"),
        "translation_model": translator.model_name,
        "translation_columns": list(translation_columns),
        "answer_source": {
            "gold_col": ds_cfg.get("gold_col"),
            "gold_parser": ds_cfg.get("gold_parser"),
        },
        "rows": rows_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_path / "translation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def translate_one_dataset(
    *,
    source_name: str,
    translator: VllmTranslator,
    args: argparse.Namespace,
) -> None:
    ds_cfg, model_overrides = load_dataset_config(source_name)
    split = str(ds_cfg["split"])
    ru_name = f"ru_{source_name}"
    output_root = (REPO_ROOT / args.output_root).resolve()
    output_path = output_root / ru_name

    if output_path.exists():
        if args.skip_existing:
            logging.info("Skipping existing dataset: %s", output_path)
            if args.write_configs:
                write_dataset_config(
                    source_name=source_name,
                    ru_name=ru_name,
                    output_path=output_path,
                    ds_cfg=ds_cfg,
                    model_overrides=model_overrides,
                )
            return
        if not args.overwrite:
            raise FileExistsError(f"{output_path} already exists. Use --overwrite or --skip-existing.")

    logging.info("Loading source dataset config: %s", source_name)
    from src.dataset_loading import load_configured_dataset

    dataset = load_configured_dataset(ds_cfg)
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    translation_columns = _translation_columns(ds_cfg, dataset.column_names, args)
    logging.info(
        "%s: %d rows, translating columns: %s",
        source_name,
        len(dataset),
        ", ".join(translation_columns),
    )

    tasks, rows = build_tasks_and_rows(
        dataset_name=source_name,
        split=split,
        ds_cfg=ds_cfg,
        dataset=dataset,
        translation_columns=translation_columns,
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_root / ".cache"
    if not cache_dir.is_absolute():
        cache_dir = REPO_ROOT / cache_dir
    cache = JsonlTranslationCache(cache_dir / f"{source_name}.jsonl")

    translate_pending_tasks(
        translator=translator,
        tasks=tasks,
        cache=cache,
        batch_size=args.batch_size,
        retries=args.retries,
    )
    apply_cached_translations(rows=rows, tasks=tasks, cache=cache)

    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from datasets import Dataset, DatasetDict

    DatasetDict({split: Dataset.from_list(rows)}).save_to_disk(str(output_path))
    write_manifest(
        output_path=output_path,
        ru_name=ru_name,
        source_name=source_name,
        ds_cfg=ds_cfg,
        translation_columns=translation_columns,
        translator=translator,
        rows_count=len(rows),
    )
    if args.write_configs:
        write_dataset_config(
            source_name=source_name,
            ru_name=ru_name,
            output_path=output_path,
            ds_cfg=ds_cfg,
            model_overrides=model_overrides,
        )
    logging.info("Saved translated dataset: %s", output_path.relative_to(REPO_ROOT))


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.info("CUDA_VISIBLE_DEVICES=%s", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))
    translator = VllmTranslator.from_args(args)
    for source_name in args.datasets:
        translate_one_dataset(source_name=source_name, translator=translator, args=args)


if __name__ == "__main__":
    main()
