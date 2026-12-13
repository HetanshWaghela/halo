"""Unit tests for the mechanistic probe's pure alignment, slicing and schema logic."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from competition.initials.scripts.mech_layer_swap import build_hybrid_adapter, lora_layer
from competition.initials.scripts.mech_probe import (
    completion_alignment,
    exact_softcap_readout,
    hidden_state_for_layer,
    paired_hint_kl_rows,
    scan_unit_spans,
    sequence_logprobs_from_scores,
    stratified_selection,
    validate_m1_document,
    validate_m2_document,
    validate_m2b_document,
    validate_probe_summary,
)


class OffsetTokenizer:
    def __init__(self, spans):
        self.spans = spans

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        del add_special_tokens, return_offsets_mapping
        ids = list(range(1, len(self.spans) + 1))
        return {"input_ids": ids, "offset_mapping": list(self.spans)}


class ReadoutMathTest(unittest.TestCase):
    def test_softcap_matches_real_forward_order(self):
        torch.manual_seed(7)
        hidden = torch.randn(3, 5, dtype=torch.float32)
        norm = nn.LayerNorm(5, elementwise_affine=False)
        head = nn.Linear(5, 11, bias=False)
        cap = 30.0
        reference = head(norm(hidden))
        reference = reference / cap
        reference = torch.tanh(reference)
        reference = reference * cap
        actual = exact_softcap_readout(hidden, norm, head, cap)
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)
        self.assertTrue(torch.all(actual.abs() <= cap))

    def test_hidden_layer_index_accepts_recorded_layers_or_embedding_included(self):
        states = [torch.full((1, 1, 1), float(index)) for index in range(5)]
        self.assertEqual(float(hidden_state_for_layer(states, 2, 5).item()), 2.0)
        embedded = [torch.zeros(1, 1, 1), *states]
        self.assertEqual(float(hidden_state_for_layer(embedded, 2, 5).item()), 2.0)
        with self.assertRaises(ValueError):
            hidden_state_for_layer(states[:3], 2, 5)


class WordSlotAlignmentTest(unittest.TestCase):
    def test_completion_alignment_uses_first_token_overlapping_each_word(self):
        completion = "I don't go"
        # I | space+don | apostrophe | t | space+go | <turn|>
        spans = [(0, 1), (1, 5), (5, 6), (6, 7), (7, 10), (10, 17)]
        aligned = completion_alignment(OffsetTokenizer(spans), completion)
        self.assertEqual(aligned["units"], ["I", "don", "t", "go"])
        self.assertEqual(aligned["unit_token_indices"], [0, 1, 2, 4])
        self.assertEqual(len(aligned["ids"]), 6)

    def test_scanner_matches_contraction_surface_units(self):
        spans = scan_unit_spans("I don't have 27th letters.")
        self.assertEqual([unit for unit, _start, _end in spans], ["I", "don", "'t", "have", "27", "th", "letters"])


def panel_row(target, prompt="Conversation so far: (none)\n\nLetters: x"):
    return {"target": target, "prompt": prompt}


def scored_row(row_id, target, wrong, *, hit=False, in_pool=False):
    return {
        "id": row_id,
        "letters": " ".join(unit[0].lower() for unit in target.split()),
        "seed": 42,
        "scores": {"exact_words@3": hit},
        "pool": {"target_in_pool": hit or in_pool, "letter_valid_samples": 2, "samples": 2},
        "target_index": 0 if hit else (2 if in_pool else -1),
        "ranked": [{"text": wrong}],
        "draws": [wrong],
    }


class ProbeKernelHelperTest(unittest.TestCase):
    def test_paired_hint_kl_uses_matching_positions_and_full_distribution(self):
        num_layers = 1
        # Index zero is the embedding in the recorded tuple; index one is decoder layer zero.
        gold_states = [torch.zeros(1, 2, 2), torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])]
        hint_states = [torch.zeros(1, 2, 2), torch.tensor([[[0.0, 0.0], [2.0, 0.0]]])]
        position = {
            "batch_index": 0,
            "row_index": 0,
            "slot": 0,
            "prediction_position": 1,
            "is_first_divergent": True,
        }
        rows = paired_hint_kl_rows(
            gold_states,
            hint_states,
            [position],
            [position],
            nn.Identity(),
            nn.Identity(),
            30.0,
            torch.device("cpu"),
            num_layers,
        )
        cap = 30.0
        base = torch.log_softmax(cap * torch.tanh(torch.tensor([1.0, 0.0]) / cap), dim=0)
        hint = torch.log_softmax(cap * torch.tanh(torch.tensor([2.0, 0.0]) / cap), dim=0)
        expected = float((torch.exp(hint) * (hint - base)).sum().item())
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["kl_divergence_nats"], expected, places=6)

    def test_sequence_logprobs_stop_before_end_tokens_and_are_vectorized_by_step(self):
        scores = (
            torch.tensor([[1.0, 3.0, 0.0], [2.0, 0.0, 1.0]]),
            torch.tensor([[0.0, 2.0, 1.0], [0.0, 3.0, 1.0]]),
            torch.tensor([[5.0, 0.0, 1.0], [0.0, 1.0, 4.0]]),
        )
        sequences = torch.tensor(
            [
                [99, 98, 1, 2, 0],
                [99, 98, 1, 1, 2],
            ]
        )
        rows = sequence_logprobs_from_scores(scores, sequences, 2, {2}, 0)
        first = torch.log_softmax(scores[0], dim=-1)
        second = torch.log_softmax(scores[1], dim=-1)
        third = torch.log_softmax(scores[2], dim=-1)
        self.assertEqual(rows[0]["token_ids"], (1,))
        self.assertAlmostEqual(rows[0]["seqlogprob"], float(first[0, 1].item()), places=6)
        self.assertEqual(rows[1]["token_ids"], (1, 1))
        self.assertAlmostEqual(rows[1]["seqlogprob"], float((first[1, 1] + second[1, 1]).item()), places=6)
        self.assertEqual(len(rows), 2)
        del third


class StratifiedSamplerTest(unittest.TestCase):
    def test_sampler_is_deterministic_and_panel_balanced_when_possible(self):
        scored = {}
        panels = {}
        for panel in ("val-long-u", "val-everyday-u"):
            panel_map = {}
            rows = []
            for category in ("hit", "inpool", "absent"):
                for index in range(3):
                    row_id = f"{panel}-{category}-{index}"
                    target = f"hello world{index}"
                    wrong = target if category == "hit" else f"hello there{index}"
                    rows.append(scored_row(row_id, target, wrong, hit=category == "hit", in_pool=category == "inpool"))
                    panel_map[row_id] = panel_row(target)
            scored[panel] = rows
            panels[panel] = panel_map
        first = stratified_selection(scored, panels, seed=42, per_panel_per_category=1)
        second = stratified_selection(scored, panels, seed=42, per_panel_per_category=1)
        self.assertEqual(first, second)
        for category in ("hit", "in_pool_miss", "pool_absent_nonname"):
            rows = [row for row in first if row["category"] == category]
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["panel"] for row in rows}, {"val-long-u", "val-everyday-u"})


class HybridAdapterSliceTest(unittest.TestCase):
    def write_adapter(self, root: Path, offset: float, extra_key: bool = False) -> None:
        root.mkdir()
        (root / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2}), encoding="utf-8")
        tensors = {}
        for layer in range(3):
            for matrix in ("lora_A.weight", "lora_B.weight"):
                key = f"base_model.model.model.language_model.layers.{layer}.self_attn.q_proj.{matrix}"
                tensors[key] = torch.full((2, 2), offset + layer, dtype=torch.float32)
        if extra_key:
            tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"] = torch.ones(2, 2)
        save_file(tensors, str(root / "adapter_model.safetensors"), metadata={"format": "pt"})

    def test_boundary_slice_key_sets_shapes_and_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lower = root / "lower"
            upper = root / "upper"
            output = root / "hybrid"
            self.write_adapter(lower, 10.0)
            self.write_adapter(upper, 20.0)
            receipt = build_hybrid_adapter(lower, upper, output, 1)
            self.assertEqual(receipt["lower_tensor_count"], 2)
            self.assertEqual(receipt["upper_tensor_count"], 4)
            tensors = load_file(str(output / "adapter_model.safetensors"))
            for key in tensors:
                layer = lora_layer(key)
                expected = 10.0 + layer if layer < 1 else 20.0 + layer
                self.assertEqual(float(tensors[key][0, 0].item()), expected)
                self.assertEqual(tuple(tensors[key].shape), (2, 2))
            self.assertIn("adapter_model.safetensors", receipt["output_sha256"])

    def test_mismatched_key_sets_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lower = root / "lower"
            upper = root / "upper"
            self.write_adapter(lower, 10.0)
            self.write_adapter(upper, 20.0, extra_key=True)
            with self.assertRaisesRegex(ValueError, "key sets differ"):
                build_hybrid_adapter(lower, upper, root / "hybrid", 1)


class JsonSchemaTest(unittest.TestCase):
    def test_experiment_document_schemas(self):
        m1 = {
            "schema": 1,
            "experiment": "m1",
            "base_model": "base",
            "revision": "rev",
            "adapters": ["base"],
            "readout": {"final_norm": "norm", "lm_head": "head", "softcap": 30.0, "formula": "x"},
            "selection": {},
            "runtime": {},
            "decision_inputs": {"m1a": {}, "m1b": {}},
            "aggregates": [],
            "first_divergent_records": [],
        }
        validate_m1_document(m1)
        m2 = {
            "schema": 1,
            "experiment": "m2",
            "base_model": "base",
            "revision": "rev",
            "attention": {"implementation": "eager", "layers": [4], "first_kv_shared_layer": 15},
            "selection": {},
            "runtime": {},
            "decision_inputs": {"m2b_attention_drift": {}},
            "aggregates": [],
        }
        validate_m2_document(m2)
        m2b = {
            "schema": 1,
            "experiment": "m2b",
            "base_model": "base",
            "revision": "rev",
            "decode": {"draws": 32, "filter": "letters", "ranking": "seqlogprob", "implementation": "test"},
            "selection": {},
            "runtime": {},
            "decision_inputs": {"m2a_kv_boundary": {}},
            "summaries": [],
            "rows": [],
        }
        validate_m2b_document(m2b)
        summary = {
            "schema": 1,
            "experiment": "summary",
            "status": "ok",
            "artifacts": {"m1": "a", "m2_attention": "b", "m2b_layer_swap": "c"},
            "adapter_sha256": {},
            "decision_inputs": {},
            "decision_rules": {"m1a_fires": False, "m1b_fires": False, "m2a_fires": False, "m2b_fires": False},
            "time": {},
            "cost": {
                "h100_hourly_usd": 4.29,
                "actual_at_wall_time_usd": 0.0,
                "expected_usd_estimate": 1.29,
                "hard_cap_usd": 1.79,
            },
        }
        validate_probe_summary(summary)
        del summary["cost"]["hard_cap_usd"]
        with self.assertRaises(ValueError):
            validate_probe_summary(summary)


if __name__ == "__main__":
    unittest.main()
