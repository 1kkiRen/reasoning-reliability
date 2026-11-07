"""Offline CPU regression for Gemma's nested decoder and reliability scores."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Gemma4Config, Gemma4TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generation import BatchResult, _decoder_layers, attach_attention_maps


class Gemma4CompatibilityTest(unittest.TestCase):
    def test_moe_attention_and_teacher_forced_probabilities(self):
        torch.manual_seed(42)
        text = Gemma4TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, global_head_dim=8, num_global_key_value_heads=2,
            max_position_embeddings=64, sliding_window=16,
            layer_types=["sliding_attention"] * 5 + ["full_attention"],
            vocab_size_per_layer_input=64, hidden_size_per_layer_input=8,
            enable_moe_block=True, num_experts=4, top_k_experts=2,
            moe_intermediate_size=16, attention_k_eq_v=True,
        )
        config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
        self.assertIs(_decoder_layers(model), model.model.language_model.layers)
        prompt, generated = [2, 9, 10], [11, 12, 13]
        ids = torch.tensor([prompt + generated])
        with torch.inference_mode():
            reference = model(input_ids=ids, output_attentions=True, use_cache=False)
        expected_log_probs = torch.log_softmax(reference.logits[0, 2:5].float(), -1)
        expected_log_probs = expected_log_probs.gather(1, torch.tensor(generated)[:, None]).squeeze(1)
        expected_diag = reference.attentions[3][0, :, 3:, 3:].diagonal(dim1=-2, dim2=-1).numpy()
        hooks_before = [(dict(layer.self_attn._forward_hooks), dict(layer.self_attn._forward_pre_hooks))
                        for layer in _decoder_layers(model)]
        result = attach_attention_maps(model, [prompt], [BatchResult("test", [], generated)])[0]
        self.assertIsNotNone(result.attention)
        np.testing.assert_allclose(result.log_probs, expected_log_probs.numpy(), rtol=1e-5)
        np.testing.assert_allclose(result.attention[0], expected_diag, rtol=1e-5)
        self.assertTrue(np.isfinite(result.attention).all())
        self.assertTrue((result.attention > 0).all())
        for layer, (hooks, pre_hooks) in zip(_decoder_layers(model), hooks_before):
            self.assertEqual(dict(layer.self_attn._forward_hooks), hooks)
            self.assertEqual(dict(layer.self_attn._forward_pre_hooks), pre_hooks)


if __name__ == "__main__":
    unittest.main()
