from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple


def apply_dataset_selection(
    dataset: Any,
    dataset_config: Dict[str, Any],
    *,
    runtime_limit: Optional[int],
    seed: int,
) -> Tuple[Any, List[int], Dict[str, Any]]:
    total_size = len(dataset)
    selected_indices = list(range(total_size))

    selection_cfg = dataset_config.get("selection") or {}
    selection_type = selection_cfg.get("type")
    selection_size = selection_cfg.get("size")
    preserve_order = bool(selection_cfg.get("preserve_order", True))

    if selection_type == "random_subset" and selection_size is not None:
        requested_size = max(0, int(selection_size))
        subset_size = min(requested_size, total_size)
        if subset_size < total_size:
            rng = random.Random(seed)
            selected_indices = rng.sample(selected_indices, subset_size)
            if preserve_order:
                selected_indices.sort()
        else:
            selected_indices = selected_indices[:subset_size]
    elif selection_type == "first_n" and selection_size is not None:
        requested_size = max(0, int(selection_size))
        selected_indices = selected_indices[: min(requested_size, total_size)]

    if runtime_limit is not None:
        limit = max(0, int(runtime_limit))
        if limit < len(selected_indices):
            selected_indices = selected_indices[:limit]

    selected_dataset = dataset.select(selected_indices)
    metadata: Dict[str, Any] = {
        "type": selection_type or "full_dataset",
        "seed": seed,
        "original_size": total_size,
        "selected_size": len(selected_indices),
        "preserve_order": preserve_order,
        "indices_saved": True,
    }
    if selection_size is not None:
        metadata["requested_size"] = int(selection_size)
    if runtime_limit is not None:
        metadata["runtime_limit"] = int(runtime_limit)

    return selected_dataset, selected_indices, metadata
