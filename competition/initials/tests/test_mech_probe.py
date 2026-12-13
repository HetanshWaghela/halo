"""Unit tests for the causal one-letter probe with a tiny KV-sharing toy model."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

from competition.initials.evaluation.jsonl import sha256_file
from competition.initials.scripts.adapter_verify import verify_adapter_weights_hash
from competition.initials.scripts.mech_causal import (
    ALL_TRANSPLANT_LAYERS,
    BOOTSTRAP_SEEDS,
    CONTROL_TOLERANCE,
    LETTERS,
    attention_measurements,
    audit_left_padding,
    branch_sequence,
    clustered_interval,
    edited_source_positions,
    exact_softcap_readout,
    find_text_model,
    flip_strata,
    left_pad_batch,
    load_prepared_rows,
    one_token_edit,
    prediction_position,
    prediction_positions,
    preregistered_rules,
    primary_routing_decision,
    readout_modules,
    run_causal_adapter,
    run_causal_batch,
    validate_complete_paired_records,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CHAT_ROWS = REPO_ROOT / "competition/initials/data/mech_probe_strict.jsonl"
SERVICE_ROWS = REPO_ROOT / "competition/initials/data/mech_probe_optional_service.jsonl"
CHAT_SHA256 = "0095f9530051de8344b6b3a7120c6da2314ac98c5e711f186c5c1d66375b1968"
SERVICE_SHA256 = "36d98634151e232967ae31a12722e2d8b4d1b834602a84f56b7df46cc8386f4c"


class TinyBlock(nn.Module):
    """Tokenwise block with causal prefix mixing only before the toy KV boundary."""

    def __init__(self, dim: int, mixing: bool, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.lin = nn.Linear(dim, dim, bias=False)
        self.mixlin = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(dim, dim, generator=generator) * 0.06)
            self.mixlin.weight.copy_(torch.randn(dim, dim, generator=generator) * 0.06)
        self.mixing = mixing

    def forward(self, hidden, *args, **kwargs):
        del args, kwargs
        output = hidden + torch.tanh(self.lin(hidden)) * 0.2
        if self.mixing:
            counts = torch.arange(1, hidden.shape[1] + 1, device=hidden.device, dtype=hidden.dtype).view(1, -1, 1)
            prefix = torch.cumsum(hidden, dim=1) / counts
            output = output + torch.tanh(self.mixlin(prefix)) * 0.2
        return output


class TinyTextModel(nn.Module):
    def __init__(self, dim: int = 8, vocab: int = 31, layers: int = 16):
        super().__init__()
        generator = torch.Generator().manual_seed(11)
        self.embed_tokens = nn.Embedding(vocab, dim)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(torch.randn(vocab, dim, generator=generator) * 0.4)
        self.layers = nn.ModuleList([TinyBlock(dim, index < 15, 100 + index) for index in range(layers)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=True)
        with torch.no_grad():
            self.norm.weight.copy_(torch.linspace(0.65, 1.35, dim))
            self.norm.bias.copy_(torch.linspace(-0.05, 0.05, dim))


class TinyCausalLM(nn.Module):
    """Tiny eval-only causal model whose first KV-sharing block is block 15."""

    def __init__(self, dim: int = 8, vocab: int = 31, layers: int = 16):
        super().__init__()
        self.model = TinyTextModel(dim, vocab, layers)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(vocab, dim, generator=generator) * 0.2)
        self.config = SimpleNamespace(final_logit_softcapping=30.0, pad_token_id=0)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        logits_to_keep=0,
        **kwargs,
    ):
        del attention_mask, position_ids, kwargs
        if use_cache is not False or logits_to_keep != 0:
            raise AssertionError("probe forward contract violated")
        hidden = self.model.embed_tokens(input_ids)
        for block in self.model.layers:
            hidden = block(hidden)
        raw = self.lm_head(self.model.norm(hidden))
        logits = 30.0 * torch.tanh(raw / 30.0)
        return SimpleNamespace(logits=logits, attentions=None)


def prepared_row(index: int, length: int = 12) -> dict:
    sequence = [2, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21, 22]
    if length != 12:
        sequence = sequence[:length]
    return {
        "id": f"row-{index}",
        "group": f"group-{index // 2}",
        "domain": "chat" if index % 2 == 0 else "service",
        "pool": index % 2,
        "long": 0,
        "prompt_hash_ok": True,
        "x": list(sequence),
        "true": [5, 8],
        "rival": [5, 6],
        "sham": [4, 10],
        "gold_id": 3,
        "rival_id": 4,
        "source_position": 5,
        "sham_position": 4,
        "prediction_position": len(sequence) - 1,
        "row_index": index,
    }


class OneTokenEditTest(unittest.TestCase):
    def test_branch_prompts_change_exactly_one_token(self):
        row = prepared_row(0)
        for branch, position in (("true", 5), ("rival", 5), ("sham", 4)):
            edited = branch_sequence(row, branch)
            changed = [index for index, pair in enumerate(zip(row["x"], edited, strict=True)) if pair[0] != pair[1]]
            self.assertEqual(changed, [position])
            self.assertEqual(len(edited), len(row["x"]))
        with self.assertRaises(ValueError):
            one_token_edit(row["x"], 5, row["x"][5])
        with self.assertRaises(ValueError):
            one_token_edit(row["x"], len(row["x"]), 3)


class TinyTransplantTest(unittest.TestCase):
    def run_batch(self):
        model = TinyCausalLM().eval()
        text_model = find_text_model(model)
        norm, lm_head = readout_modules(model)
        rows = [prepared_row(0), prepared_row(1)]
        return run_causal_batch(
            model,
            text_model,
            rows,
            0,
            torch.device("cpu"),
            norm,
            lm_head,
            30.0,
        )

    def test_transplant_hook_and_block15_null_on_toy_kv_sharing_stack(self):
        result = self.run_batch()
        self.assertTrue(result["validity"]["passed"])
        for control in result["controls"].values():
            self.assertLessEqual(control["max_abs_logit_diff"], CONTROL_TOLERANCE)
            self.assertLessEqual(control["max_abs_margin_diff"], CONTROL_TOLERANCE)
        clean = result["outputs"]["clean"]["margins"]
        for key in ("p15_true", "p15_rival"):
            torch.testing.assert_close(result["outputs"][key]["margins"], clean, rtol=0.0, atol=0.0)
        difference = result["outputs"]["p14_true"]["margins"] - result["outputs"]["p14_rival"]["margins"]
        self.assertGreater(float(difference.abs().max().item()), 0.0005)
        self.assertEqual(set(result["outputs"]["true"]["captures"]), set(ALL_TRANSPLANT_LAYERS))
        self.assertEqual(tuple(result["outputs"]["true"]["captures"][14].shape), (2, 8))

    def test_readout_parity_applies_final_norm_exactly_once(self):
        result = self.run_batch()
        self.assertTrue(result["readout_parity"]["passed"])
        self.assertLess(result["readout_parity"]["max_abs_logit_diff"], 0.0001)
        model = TinyCausalLM().eval()
        _text_model = find_text_model(model)
        norm, lm_head = readout_modules(model)
        hidden = torch.randn(2, 8, generator=torch.Generator().manual_seed(19))
        once = exact_softcap_readout(hidden, norm, lm_head, 30.0)
        raw_twice = lm_head(norm(norm(hidden)))
        twice = 30.0 * torch.tanh(raw_twice / 30.0)
        self.assertGreater(float((once - twice).abs().max().item()), 0.001)

    def test_deadline_returns_honestly_marked_partial_causal_result(self):
        model = TinyCausalLM().eval()
        text_model = find_text_model(model)
        norm, lm_head = readout_modules(model)
        result = run_causal_adapter(
            model,
            text_model,
            [prepared_row(0), prepared_row(1)],
            "base",
            0,
            torch.device("cpu"),
            norm,
            lm_head,
            30.0,
            2,
            deadline_exceeded=lambda: True,
        )
        self.assertTrue(result["incomplete"])
        self.assertIn("internal time budget", result["incomplete_reason"])
        self.assertEqual(result["records"][0]["margins"], {})


def tiny_gemma_model() -> Gemma4ForConditionalGeneration:
    torch.manual_seed(17)
    layer_types = ["sliding_attention" if index not in {4, 9, 14, 15} else "full_attention" for index in range(16)]
    text_config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=64,
        num_kv_shared_layers=1,
        layer_types=layer_types,
        sliding_window=8,
        final_logit_softcapping=30.0,
        pad_token_id=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        attn_implementation="eager",
    )
    config = Gemma4Config(text_config=text_config, vision_config=None, audio_config=None)
    return Gemma4ForConditionalGeneration(config).eval()


def gemma_row(index: int, length: int = 12) -> dict:
    sequence = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13][:length]
    return {
        "id": f"gemma-{index}",
        "group": "gemma-group",
        "domain": "chat",
        "pool": 0,
        "long": 0,
        "x": list(sequence),
        "true": [5, 16],
        "rival": [5, 17],
        "sham": [4, 18],
        "gold_id": 20,
        "rival_id": 21,
        "source_position": 5,
        "sham_position": 4,
        "prediction_position": len(sequence) - 1,
        "row_index": index,
    }


class TinyRealArchitectureTest(unittest.TestCase):
    def test_real_decoder_hooks_readout_parity_and_block15_null(self):
        model = tiny_gemma_model()
        text_model = find_text_model(model)
        self.assertEqual(int(text_model.first_kv_shared_layer_idx), 15)
        norm, lm_head = readout_modules(model)
        result = run_causal_batch(
            model,
            text_model,
            [gemma_row(0), gemma_row(1)],
            0,
            torch.device("cpu"),
            norm,
            lm_head,
            30.0,
        )
        self.assertTrue(result["validity"]["passed"])
        self.assertTrue(result["readout_parity"]["passed"])
        self.assertLess(result["readout_parity"]["max_abs_logit_diff"], 0.0001)
        difference = result["outputs"]["p14_true"]["margins"] - result["outputs"]["p14_rival"]["margins"]
        self.assertGreater(float(difference.abs().max().item()), 0.00001)

    def test_real_decoder_left_padding_audit_passes(self):
        model = tiny_gemma_model()
        rows = [gemma_row(0, 12), gemma_row(1, 9), gemma_row(2, 12)]
        audit = audit_left_padding(model, rows, 0, torch.device("cpu"))
        self.assertTrue(audit["passed"])
        self.assertLess(audit["max_abs_logit_diff"], 0.0001)
        self.assertEqual(audit["lengths"], [12, 9])


class PeftAdapterContextTest(unittest.TestCase):
    def test_base_and_tail_contexts_drive_real_wrapped_decoder(self):
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415

        from competition.initials.scripts.mech_causal import adapter_context  # noqa: PLC0415

        torch.manual_seed(23)
        config = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(tiny_gemma_model(), config, adapter_name="tail").eval()
        for parameter in model.parameters():
            if parameter.ndim == 2 and parameter.shape[0] == 32 and parameter.shape[1] == 2:
                torch.nn.init.normal_(parameter, std=0.1)
        text_model = find_text_model(model)
        norm, lm_head = readout_modules(model)
        rows = [gemma_row(0), gemma_row(1)]
        outputs = {}
        for adapter in ("base", "tail"):
            with adapter_context(model, adapter):
                outputs[adapter] = run_causal_batch(
                    model,
                    text_model,
                    rows,
                    0,
                    torch.device("cpu"),
                    norm,
                    lm_head,
                    30.0,
                )
            self.assertTrue(outputs[adapter]["validity"]["passed"])
        self.assertGreater(
            float((outputs["base"]["outputs"]["clean"]["logits"] - outputs["tail"]["outputs"]["clean"]["logits"]).abs().max()),
            0.00001,
        )


class PositionAndPaddingTest(unittest.TestCase):
    def test_prediction_position_is_before_the_competing_token(self):
        self.assertEqual(prediction_position(20, 3), 22)
        row = prepared_row(0)
        prompt_length = len(row["x"]) - 3
        token_index = 3
        self.assertEqual(prediction_position(prompt_length, token_index), len(row["x"]) - 1)

    def test_left_padding_preserves_real_token_positions_and_adjusts_hooks(self):
        rows = [prepared_row(0, length=12), prepared_row(1, length=9)]
        encoded, pads = left_pad_batch([row["x"] for row in rows], 0, torch.device("cpu"))
        self.assertEqual(pads, [0, 3])
        self.assertEqual(encoded["position_ids"][0].tolist(), list(range(12)))
        self.assertEqual(encoded["position_ids"][1].tolist(), [0, 0, 0, *range(9)])
        self.assertEqual(encoded["attention_mask"][1].tolist(), [0, 0, 0, *([1] * 9)])
        self.assertEqual(edited_source_positions(rows, pads), [5, 8])
        self.assertEqual(prediction_positions(rows, pads), [11, 11])

    def test_attention_measurement_reads_the_prediction_position(self):
        rows = [prepared_row(0), prepared_row(1)]
        width = 12
        attentions = [torch.zeros(2, 1, width, width) for _layer in range(16)]
        attentions[14][0, 0, 11, 5] = 0.7
        attentions[14][0, 0, 11, 4] = 0.2
        attentions[14][1, 0, 11, 5] = 0.6
        attentions[14][1, 0, 11, 4] = 0.3
        rows_out = attention_measurements(attentions, rows, [0, 0], [14])
        self.assertAlmostEqual(rows_out[0]["edited_source_mass"], 0.7, places=6)
        self.assertAlmostEqual(rows_out[0]["sham_source_mass"], 0.2, places=6)
        self.assertAlmostEqual(rows_out[1]["edited_source_mass"], 0.6, places=6)
        self.assertEqual(rows_out[1]["prediction_position"], 11)


class RuleMathTest(unittest.TestCase):
    def make_records(self, adapter: str) -> list[dict]:
        rows = []
        for index in range(12):
            base_effect = 0.5
            tail_effect = 2.0
            effect = base_effect if adapter == "base" else tail_effect
            margins = {
                "clean": -0.2,
                "true": effect,
                "sham": 0.0,
                "rival": -0.7,
                "p13_true": 1.8,
                "p13_rival": 1.1,
                "p14_true": 2.0,
                "p14_rival": 1.0,
                "p15_true": -0.2,
                "p15_rival": -0.2,
            }
            rows.append(
                {
                    "id": f"r{index}",
                    "group": f"g{index // 3}",
                    "domain": "chat" if index % 2 == 0 else "service",
                    "pool": index % 2,
                    "margins": margins,
                    "logit_pairs": {key: [value, 0.0] for key, value in margins.items()},
                }
            )
        return rows

    def test_preregistered_rule_math_and_booleans(self):
        causal = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        rules = preregistered_rules(causal, resamples=200)
        tail = rules["per_adapter"]["tail"]
        self.assertEqual(tail["hint_true_minus_sham"]["point"], 2.0)
        self.assertTrue(tail["hint_true_minus_sham"]["median_above_1_nat"])
        self.assertTrue(tail["hint_true_minus_sham"]["positive_lower_bound"])
        self.assertTrue(tail["rival_minus_sham"]["negative_upper_bound"])
        self.assertTrue(tail["strong_steering"])
        self.assertFalse(tail["weak_steering"])
        self.assertEqual(tail["steering_classification"], "strong")
        self.assertTrue(tail["causal_one_letter_fires"])
        self.assertTrue(tail["block14_route_fires"])
        self.assertEqual(tail["hint_true_minus_sham"]["seed"], BOOTSTRAP_SEEDS["true_minus_sham"])
        self.assertEqual(tail["rival_minus_sham"]["seed"], BOOTSTRAP_SEEDS["rival_minus_sham"])
        self.assertEqual(tail["block14_true_minus_rival_transplant"]["seed"], BOOTSTRAP_SEEDS["block14"])
        treatment = rules["tail_minus_base_treatment"]
        self.assertEqual(treatment["median"]["point"], 1.5)
        self.assertEqual(treatment["median"]["seed"], BOOTSTRAP_SEEDS["tail_minus_base"])
        self.assertTrue(treatment["clears_zero"])
        self.assertTrue(treatment["fires"])
        repeat = preregistered_rules(causal, resamples=200)
        self.assertEqual(repeat, rules)

    def test_weak_inconclusive_and_invalid_routing_are_distinct(self):
        causal = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        for row in causal["tail"]:
            row["margins"]["true"] = 0.5
            row["margins"]["rival"] = 0.2
        rules = preregistered_rules(causal, resamples=100)
        tail = rules["per_adapter"]["tail"]
        self.assertTrue(tail["weak_steering"])
        self.assertEqual(tail["steering_classification"], "weak")
        validity = {
            "base": {"probe_checks_passed": True},
            "tail": {"probe_checks_passed": True},
        }
        routing = primary_routing_decision(rules, validity)
        self.assertEqual(routing["probe_result"], "weak")
        self.assertTrue(routing["weak_steering"])
        validity["tail"]["probe_checks_passed"] = False
        invalid = primary_routing_decision(rules, validity)
        self.assertEqual(invalid["probe_result"], "invalid")
        self.assertTrue(invalid["invalid"])
        self.assertFalse(invalid["weak_steering"])
        self.assertFalse(invalid["block14_route"])
        wide = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        for index, row in enumerate(wide["tail"]):
            row["margins"]["true"] = 0.0 if index % 2 else 2.0
            row["margins"]["rival"] = -1.0 if index % 2 else 0.5
        wide_rules = preregistered_rules(wide, resamples=100)
        self.assertEqual(wide_rules["per_adapter"]["tail"]["steering_classification"], "inconclusive")

    def test_complete_paired_record_validation_rejects_missing_and_nonfinite(self):
        causal = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        validate_complete_paired_records(causal)
        missing = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        del missing["tail"][0]["margins"]["p14_true"]
        with self.assertRaisesRegex(ValueError, "missing required margins"):
            validate_complete_paired_records(missing)
        nonfinite = {"base": self.make_records("base"), "tail": self.make_records("tail")}
        nonfinite["base"][0]["margins"]["true"] = float("nan")
        with self.assertRaisesRegex(ValueError, "not finite"):
            validate_complete_paired_records(nonfinite)

    def test_clustered_interval_respects_dialogue_clusters(self):
        interval = clustered_interval([1.0, 1.1, -2.0], ["a", "a", "b"], "mean", resamples=100, seed=3)
        self.assertEqual(interval["clusters"], 2)
        self.assertEqual(interval["rows"], 3)
        self.assertAlmostEqual(interval["point"], (1.0 + 1.1 - 2.0) / 3.0)

    def test_flip_strata_report_chat_service_and_absent_present(self):
        rows = self.make_records("tail")
        flips = flip_strata({"tail": rows})
        true_rows = [row for row in flips if row["condition"] == "true"]
        self.assertEqual({(row["domain"], row["stratum"]) for row in true_rows}, {
            ("chat", "absent"),
            ("service", "present"),
        })
        self.assertTrue(all(row["flips_to_gold"] == row["rows"] for row in true_rows))


class ProbeDocumentsOrchestrationTest(unittest.TestCase):
    def test_tiny_end_to_end_documents_include_supplement_lens_and_attention(self):
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415

        from competition.initials.scripts import mech_probe  # noqa: PLC0415

        class TinyTokenizer:
            def decode(self, token, **kwargs):
                del token, kwargs
                return " h"

            def convert_ids_to_tokens(self, ids):
                if isinstance(ids, int):
                    return "a"
                return ["a" for _id in ids]

        def rows():
            result = []
            for index in range(4):
                row = gemma_row(index, 12)
                row["domain"] = "chat" if index < 2 else "service"
                row["pool"] = index % 2
                row["group"] = f"orchestration-{index}"
                result.append(row)
            return result

        def adapters():
            config = LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(tiny_gemma_model(), config, adapter_name="tail")
            model.add_adapter("ce", config)
            return model.eval()

        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(mech_probe, "input_rows", side_effect=lambda **kwargs: rows()),
                patch.object(mech_probe, "verify_adapter_hashes", side_effect=lambda path, expected: dict(expected)),
                patch.object(
                    mech_probe,
                    "load_model_and_tokenizer",
                    side_effect=lambda *args: (TinyTokenizer(), tiny_gemma_model()),
                ),
                patch.object(mech_probe, "attach_adapters", side_effect=lambda base, optional: adapters()),
            ):
                summary = mech_probe.probe_documents(Path(temporary), batch_size=2, bootstrap_resamples=20)
            self.assertEqual(summary["status"], "ok")
            self.assertIsNone(summary["priority2"]["lens_error"])
            self.assertIsNone(summary["priority2"]["attention_error"])
            self.assertTrue((Path(temporary) / "causal-one-letter.json").is_file())
            self.assertTrue((Path(temporary) / "causal-service-diagnostic-withheld.json").is_file())
            self.assertTrue((Path(temporary) / "exploratory-logit-lens.json").is_file())
            self.assertTrue((Path(temporary) / "exploratory-attention.json").is_file())
            self.assertTrue((Path(temporary) / "exploratory-service-withheld.json").is_file())
            causal = json.loads((Path(temporary) / "causal-one-letter.json").read_text())
            self.assertTrue(all(row["domain"] == "chat" for rows in causal["rows"].values() for row in rows))
            self.assertEqual(causal["inputs"]["chat"]["rows"], 2)
            self.assertEqual(causal["inputs"]["service"]["rows"], 2)
            self.assertIn("routing", causal)
            self.assertEqual(summary["decision_rules"]["primary_domain"], "chat")
            service = json.loads((Path(temporary) / "causal-service-diagnostic-withheld.json").read_text())
            self.assertTrue(service["diagnostic_only"])
            self.assertTrue(service["withheld_until_selection_ends"])
            self.assertTrue(all(row["domain"] == "service" for rows in service["rows"].values() for row in rows))
            lens = json.loads((Path(temporary) / "exploratory-logit-lens.json").read_text())
            self.assertTrue(all(row["domain"] == "chat" for row in lens["measurements"]))
            attention = json.loads((Path(temporary) / "exploratory-attention.json").read_text())
            self.assertTrue(all(row["domain"] == "chat" for row in attention["measurements"]))
            exploratory_service = json.loads((Path(temporary) / "exploratory-service-withheld.json").read_text())
            self.assertTrue(exploratory_service["withheld_until_selection_ends"])
            self.assertTrue(all(row["domain"] == "service" for row in exploratory_service["lens"]["measurements"]))
            self.assertTrue(all(row["domain"] == "service" for row in exploratory_service["attention"]["measurements"]))


class InputAndAdapterVerificationTest(unittest.TestCase):
    def test_prepared_inputs_are_pinned_and_valid(self):
        chat = load_prepared_rows(CHAT_ROWS, "chat", CHAT_SHA256)
        service = load_prepared_rows(SERVICE_ROWS, "service", SERVICE_SHA256)
        self.assertEqual(len(chat), 253)
        self.assertEqual(len(service), 48)
        self.assertEqual(len({row["group"] for row in chat}), 253)
        self.assertEqual(len({row["group"] for row in service}), 48)
        self.assertTrue(all(row["true"][0] == row["rival"][0] != row["sham"][0] for row in chat + service))
        self.assertTrue(all(row["true"][0] < len(row["x"]) - 1 for row in chat + service))

    def test_optional_adapter_weight_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
            (root / "adapter_model.safetensors").write_bytes(b"weights")
            expected = sha256_file(root / "adapter_model.safetensors")
            actual = verify_adapter_weights_hash(root, expected)
            self.assertEqual(actual["adapter_model.safetensors"], expected)
            with self.assertRaisesRegex(ValueError, "weight hash mismatch"):
                verify_adapter_weights_hash(root, "0" * 64)

    def test_letter_vocab_is_the_preregistered_ascii_alphabet(self):
        self.assertEqual(LETTERS, "abcdefghijklmnopqrstuvwxyz")


if __name__ == "__main__":
    unittest.main()
