"""Verify CLI artifacts without a model download or a platform service."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset_selection import apply_dataset_selection
from src.input_snapshot import input_snapshot_paths, write_input_snapshot


class Dataset(list):
    def select(self, indices):
        return Dataset(self[i] for i in indices)


class RuntimeArtifactTests(unittest.TestCase):
    def test_snapshot_preserves_selected_rows_prompts_and_reference_answers(self):
        rows = Dataset({"question": f"Вопрос {i}", "context": "```\n<script>text</script>",
                        "answer": str(i)} for i in range(20))
        rows, indices, selection = apply_dataset_selection(
            rows, {"selection": {"type": "random_subset", "size": 7, "preserve_order": False}},
            runtime_limit=2, seed=42,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.json"
            prompts = ["Solve: " + row["question"] for row in rows]
            golds = [row["answer"] for row in rows]
            js, md = write_input_snapshot(
                path, dataset="fixture", dataset_config={"question_col": "question", "input_col": "context"},
                rows=rows, prompts=prompts, golds=golds, source_indices=indices,
                dataset_selection=selection, seed=42, prompt_config="fixture_prompt",
            )
            self.assertEqual((js, md), input_snapshot_paths(path))
            data = json.loads(js.read_text())
            self.assertEqual(data["metadata"]["sample_count"], 2)
            self.assertEqual([s["source_index"] for s in data["samples"]], indices)
            self.assertEqual([s["source_row"] for s in data["samples"]], rows)
            self.assertEqual([s["prompt"] for s in data["samples"]], prompts)
            self.assertEqual([s["reference_answer"] for s in data["samples"]], golds)
            self.assertIn("````text", md.read_text())
            self.assertFalse(path.exists())

    def test_mismatched_snapshot_lengths_do_not_write_partial_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.json"
            with self.assertRaises(ValueError):
                write_input_snapshot(
                    path, dataset="fixture", dataset_config={"question_col": "question"},
                    rows=[{"question": "q"}], prompts=[], golds=["a"], source_indices=[0],
                    dataset_selection={}, seed=42, prompt_config="fixture",
                )
            self.assertTrue(all(not p.exists() for p in input_snapshot_paths(path)))

    def test_generate_cli_saves_inputs_before_loading_a_model(self):
        from datasets import Dataset as HFDataset
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "dataset"
            HFDataset.from_list([
                {"question": "How much is one plus one?", "answer": "Reasoning\n#### 2"},
                {"question": "How much is two plus two?", "answer": "Reasoning\n#### 4"},
                {"question": "Unused question", "answer": "#### 0"},
            ]).save_to_disk(str(data))
            model = base / "invalid-model"
            model.mkdir()
            output = base / "run" / "generations.json"
            env = dict(os.environ, INPUT_IN_DATASET=str(data), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            result = subprocess.run([
                sys.executable, str(ROOT / "generate.py"), "--dataset", "gsm8k", "--model", str(model),
                "--generation-backend", "transformers", "--limit", "2", "--seed", "42", "--output", str(output),
            ], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0, "The deliberately invalid model must fail to load")
            js, md = input_snapshot_paths(output)
            self.assertTrue(js.is_file(), result.stdout + result.stderr)
            self.assertTrue(md.is_file())
            samples = json.loads(js.read_text())["samples"]
            self.assertEqual([s["source_index"] for s in samples], [0, 1])
            self.assertEqual([s["reference_answer"] for s in samples], ["2", "4"])
            self.assertEqual([s["source_row"]["answer"] for s in samples], ["Reasoning\n#### 2", "Reasoning\n#### 4"])
            self.assertFalse(output.exists())


    def test_offline_cli_keeps_global_quality_and_exports_filtered_length_baseline(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            counts = [2, 3, 10, 4, 5]
            data = {'version': 2, 'metadata': {'model_name': 'offline/synthetic', 'dataset': 'synthetic', 'seed': 42}, 'preds': ['0.5', '2', '', '3', 'wrong'], 'golds': ['1/2', '2', '9', '4', '1'], 'raw_texts': ['solution'] * 5, 'all_prompts': ['question'] * 5, 'log_likelihoods': [[-0.1 * (i + 1)] * n for i, n in enumerate(counts)], 'all_greedy_tokens': [list(range(n)) for n in counts], 'source_indices': list(range(5))}
            source = out / 'generations.json'
            source.write_text(json.dumps(data))
            table, scores = (out / 'metrics.md', out / 'scores.parquet')
            result = subprocess.run([sys.executable, str(ROOT / 'evaluate.py'), '--generations', str(source), '--quality-metric', 'math', '--exclude-empty-answers', '--auroc-bootstrap', '50', '--output', str(table), '--ue-scores-output', str(scores)], cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = table.read_text().splitlines()
            header = [x.strip() for x in lines[0].strip('|').split('|')]
            rows = [dict(zip(header, [x.strip() for x in line.strip('|').split('|')])) for line in lines[2:]]
            self.assertEqual(len(rows), 3)
            self.assertEqual({r['N'] for r in rows}, {'4'})
            self.assertEqual({r['Accuracy'] for r in rows}, {'0.4000'})
            self.assertEqual({r['MeanQuality'] for r in rows}, {'0.4000'})
            length = next((r for r in rows if r['Estimator'] == 'AnswerLength'))
            self.assertEqual(length['AUROC'], '1.0000')
            self.assertEqual(length['ECE'], 'N/A')
            self.assertTrue(0 <= float(length['AUROC_low']) <= float(length['AUROC_high']) <= 1)
            records = pq.read_table(scores).to_pylist()
            self.assertEqual(len(records), 15)
            excluded = [r for r in records if r['sample_idx'] == 2]
            self.assertEqual(len(excluded), 3)
            self.assertTrue(all((r['is_finite'] and (not r['used_in_metrics']) for r in excluded)))
            lengths = [r['ue_score'] for r in records if r['ue_name'] == 'answer_length']
            self.assertEqual(lengths, counts)
            self.assertEqual(json.loads(source.read_text()), data)

if __name__ == "__main__":
    unittest.main()
