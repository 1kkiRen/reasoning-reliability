from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_selection import apply_dataset_selection


class FakeDataset:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def select(self, indices):
        return FakeDataset([self.values[i] for i in indices])


def test_random_subset_selection_is_deterministic_and_records_indices():
    ds_cfg = {
        "selection": {
            "type": "random_subset",
            "size": 5,
            "preserve_order": True,
        }
    }
    dataset = FakeDataset(range(20))

    selected_a, indices_a, meta_a = apply_dataset_selection(
        dataset,
        ds_cfg,
        runtime_limit=None,
        seed=42,
    )
    selected_b, indices_b, meta_b = apply_dataset_selection(
        dataset,
        ds_cfg,
        runtime_limit=None,
        seed=42,
    )

    assert indices_a == indices_b
    assert indices_a == sorted(indices_a)
    assert selected_a.values == selected_b.values
    assert meta_a["selected_size"] == 5
    assert meta_b["seed"] == 42


def test_first_n_selection_takes_prefix_and_records_indices():
    ds_cfg = {
        "selection": {
            "type": "first_n",
            "size": 5,
        }
    }
    dataset = FakeDataset(range(20))

    selected, indices, meta = apply_dataset_selection(
        dataset,
        ds_cfg,
        runtime_limit=None,
        seed=42,
    )

    assert indices == [0, 1, 2, 3, 4]
    assert selected.values == [0, 1, 2, 3, 4]
    assert meta["selected_size"] == 5
    assert meta["requested_size"] == 5


def test_runtime_limit_is_applied_after_dataset_subset():
    ds_cfg = {
        "selection": {
            "type": "random_subset",
            "size": 6,
            "preserve_order": True,
        }
    }
    dataset = FakeDataset(range(20))

    selected, indices, meta = apply_dataset_selection(
        dataset,
        ds_cfg,
        runtime_limit=3,
        seed=7,
    )

    assert len(indices) == 3
    assert selected.values == [dataset.values[i] for i in indices]
    assert meta["runtime_limit"] == 3
