"""Save the selected evaluation inputs independently of model outputs."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable


def input_snapshot_paths(generations_path: str | Path) -> tuple[Path, Path]:
    path = Path(generations_path)
    return path.with_suffix('.inputs.json'), path.with_suffix('.inputs.md')


def _text_block(value: Any) -> str:
    text = str(value)
    # Dataset text may contain Markdown fences or HTML; render it as plain text.
    fence = '`' * max(3, 1 + max((len(m[0]) for m in re.finditer(r'`+', text)), default=0))
    return f'{fence}text\n{text}\n{fence}\n'


def write_input_snapshot(
    generations_path: str | Path,
    *,
    dataset: str,
    dataset_config: dict[str, Any],
    rows: Iterable[dict[str, Any]],
    prompts: list[str],
    golds: list[str],
    source_indices: list[int],
    dataset_selection: dict[str, Any],
    seed: int,
    prompt_config: str,
) -> tuple[Path, Path]:
    """Preserve selected rows in generation order, including original answers."""
    rows = list(rows)
    if not (len(rows) == len(prompts) == len(golds) == len(source_indices)):
        raise ValueError('Input snapshot rows, prompts, answers and indices must have equal lengths')
    samples = []
    for position, row in enumerate(rows):
        samples.append({
            'position': position + 1,
            'source_index': source_indices[position],
            'question': str(row.get(dataset_config['question_col'], '') or ''),
            'input': str(row.get(dataset_config['input_col'], '') or '') if dataset_config.get('input_col') else '',
            'reference_answer': golds[position],
            'prompt': prompts[position],
            'source_row': dict(row),
        })
    payload = {
        'version': 1,
        'metadata': {
            'dataset': dataset,
            'seed': seed,
            'prompt_config': prompt_config,
            'sample_count': len(samples),
            'dataset_selection': dataset_selection,
            'source_index_base': 0,
            'prompt_format': 'task prompt before tokenizer chat template',
        },
        'samples': samples,
    }
    json_path, md_path = input_snapshot_paths(generations_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    sections = [
        '# Входные данные запуска\n',
        f'Датасет: {dataset}. Задач в выбранной выборке: {len(samples)}. Сид: {seed}.\n',
        'Ниже приведены вопросы и эталонные ответы выбранной выборки. '
        'Исходные индексы считаются с нуля. Полные исходные строки и промпты '
        'до применения шаблона чата токенизатора сохранены в inputs.json.\n',
    ]
    for sample in samples:
        sections += [
            f"## Задача {sample['position']} — индекс {sample['source_index']}\n",
            '### Вопрос\n', _text_block(sample['question']),
        ]
        if sample['input']:
            sections += ['### Дополнительный вход\n', _text_block(sample['input'])]
        sections += ['### Эталонный ответ\n', _text_block(sample['reference_answer'])]
    md_path.write_text('\n'.join(sections), encoding='utf-8')
    return json_path, md_path
