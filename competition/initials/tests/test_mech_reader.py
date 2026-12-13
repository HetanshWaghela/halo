"""CPU fixtures for the round-50 same-initial reader study."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from torch import nn
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

from competition.initials.scripts import mech_reader
from competition.initials.scripts.mech_causal import readout_modules
from competition.initials.scripts.mech_probe import (
    AdapterContextError,
    checked_adapter_context,
    fp32_readout_difference,
    load_locked_pairs,
    run_reader_split_probe,
    verify_r50_adapter_anchor,
    verify_r50_adapter_machine,
    verify_r50_adapter_tensors,
)
from competition.initials.scripts.mech_reader import (
    ALL_CONDITIONS,
    CORE_CONDITIONS,
    FULL_ATTENTION,
    INTERVENTION_STATE_NAMES,
    PAIR49_INPUT_SHA256,
    READER_SPLIT_CONDITIONS,
    READER_SPLIT_MEASUREMENT_PLAN,
    ReaderParityError,
    calculate_position_stats,
    check_tensor,
    measure_pair_readout_parity,
    pack_intervention_state,
    run_position_match,
    unpack_intervention_state,
)

torch.set_num_threads(1)

ROW = {
    "id": "synthetic",
    "prompt_hash_ok": True,
    "sham": [5, 91],
    "group": "toy",
    "x": [2, 8, 5, 6, 4, 8, 6, 9, 14, 3, 4, 11, 23, 17, 31, 23, 36],
    "true": [6, 88],
    "rival": [6, 89],
    "gold_id": 42,
    "rival_id": 43,
}
AUDIT = {"id": "synthetic", "decoy_pos": 3, "truepos": 6, "earlier": 1, "second_revealed": False, "natural": None}


def tiny_reader_model(dtype=torch.float32) -> Gemma4ForConditionalGeneration:
    torch.manual_seed(49)
    layer_types = ["sliding_attention"] * 35
    for index in (4, 9, 14, 19, 24, 29, 34):
        layer_types[index] = "full_attention"
    text_config = Gemma4TextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=35,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=16,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=96,
        num_kv_shared_layers=20,
        layer_types=layer_types,
        sliding_window=32,
        max_position_embeddings=64,
        final_logit_softcapping=30.0,
        pad_token_id=0,
        enable_moe_block=False,
        use_double_wide_mlp=True,
        attn_implementation="sdpa",
    )
    config = Gemma4Config(text_config=text_config, vision_config=None, audio_config=None, attn_implementation="sdpa")
    model = Gemma4ForConditionalGeneration(config).eval()
    text = model.model.language_model
    with torch.no_grad():
        text.embed_tokens.weight.mul_(50.0)
        text.norm.weight.copy_(torch.linspace(0.7, 1.4, text.norm.weight.numel()))
    return model.to(dtype)


def run_real_fixture(include_input=True):
    model = tiny_reader_model()
    return model, run_position_match(model, model.model.language_model, ROW, AUDIT, include_input)


class FakeAttention(nn.Module):
    def __init__(self, index, layer_type, mode):
        super().__init__()
        self.layer_idx = index
        self.layer_type = layer_type
        self.is_kv_shared_layer = index >= 15
        self.store_full_length_kv = index in (13, 14)
        self.mode = mode

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, shared_kv_states=None, cache=None, **kwargs):
        del position_embeddings, attention_mask, cache, kwargs
        width = hidden_states.shape[1]
        positions = torch.arange(width, device=hidden_states.device, dtype=hidden_states.dtype).view(1, 1, width, 1)
        key = torch.zeros(1, 1, width, 4, device=hidden_states.device, dtype=hidden_states.dtype)
        value = torch.zeros_like(key)
        key[:, :, :, 0] = hidden_states[:, :, 0] + 0.01 * positions[:, :, :, 0]
        key[:, :, :, 2] = 1.0
        value[:, :, :, 1] = hidden_states[:, :, 0] - 0.02 * positions[:, :, :, 0]
        value[:, :, :, 3] = 1.0
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = (key, value)
        output = torch.zeros_like(hidden_states)
        if self.is_kv_shared_layer and self.layer_type == FULL_ATTENTION and self.mode == "late":
            shared_key, shared_value = shared_kv_states[self.layer_type]
            weights = (torch.arange(width, device=hidden_states.device, dtype=hidden_states.dtype) + 1.0) / width
            signal = (0.3 * shared_key[0, 0, :, 0] + 0.7 * shared_value[0, 0, :, 1]) * weights
            output[0, -1, 0] = signal.sum() * 0.25
        return output, None


class FakeBlock(nn.Module):
    def __init__(self, index, layer_type, mode):
        super().__init__()
        self.self_attn = FakeAttention(index, layer_type, mode)
        self.index = index
        self.mode = mode

    def forward(self, hidden_states, per_layer_input, **kwargs):
        if self.mode == "immediate" and self.index == 0:
            width = hidden_states.shape[1]
            weights = (torch.arange(width, device=hidden_states.device, dtype=hidden_states.dtype) + 1.0) / width
            hidden_states = hidden_states.clone()
            hidden_states[0, -1, 0] += (hidden_states[0, :, 0] * weights).sum()
        attention, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=None,
            attention_mask=None,
            cache=None,
            **kwargs,
        )
        return hidden_states + attention + 0.0 * per_layer_input.sum()


class FakeText(nn.Module):
    def __init__(self, mode, vocab=96, dim=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        with torch.no_grad():
            self.embed_tokens.weight.zero_()
            self.embed_tokens.weight[88, 0] = 1.0
            self.embed_tokens.weight[89, 0] = -1.0
        self.layers = nn.ModuleList()
        for index in range(35):
            layer_type = "full_attention" if index in (4, 9, 14, 19, 24, 29, 34) else "sliding_attention"
            self.layers.append(FakeBlock(index, layer_type, mode))
        self.norm = nn.Identity()
        self.config = SimpleNamespace(vocab_size=vocab, final_logit_softcapping=30.0)


class FakeReaderModel(nn.Module):
    def __init__(self, mode, vocab=96, dim=8):
        super().__init__()
        self.model = FakeText(mode, vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[42, 0] = 1.0
            self.lm_head.weight[43, 0] = -1.0
        self.config = SimpleNamespace(final_logit_softcapping=30.0)
        self.mode = mode

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0, output_attentions=False, output_hidden_states=False, **kwargs):
        del attention_mask, use_cache, output_attentions, output_hidden_states, kwargs
        if logits_to_keep != 0:
            raise AssertionError("fake requires full logits")
        hidden = self.model.embed_tokens(input_ids).clone()
        width = input_ids.shape[1]
        shared = {}
        for layer in self.model.layers:
            per_layer_input = torch.zeros(1, width, 4, device=input_ids.device, dtype=hidden.dtype)
            hidden = layer(hidden, per_layer_input, shared_kv_states=shared)
        if self.mode == "count":
            hidden = hidden.clone()
            hidden[0, -1, 0] = float((input_ids == 88).sum().item() - (input_ids == 89).sum().item())
        raw = self.lm_head(self.model.norm(hidden))
        logits = 30.0 * torch.tanh(raw / 30.0)
        return SimpleNamespace(logits=logits)


def fake_stats(mode):
    model = FakeReaderModel(mode).eval()
    return run_position_match(model, model.model, ROW, AUDIT, include_input_factorial=False, audit_hinted_parity=False)["stats"]


def test_hand_computable_fake_models_recover_registered_contrasts():
    count = fake_stats("count")
    assert count["S"] == pytest.approx(0.0, abs=1e-7)
    assert count["exchange"] == pytest.approx(0.0, abs=1e-7)
    immediate = fake_stats("immediate")
    assert immediate["S"] > 0.0
    assert immediate["D"] == pytest.approx(0.0, abs=1e-7)
    late = fake_stats("late")
    assert late["S"] > 0.0
    assert late["D"] == pytest.approx(late["S"], abs=1e-6)
    assert late["late_only"] == pytest.approx(late["S"], abs=1e-6)


def test_real_fixture_core_factorial_split_and_hook_cleanup():
    model = tiny_reader_model()
    text = model.model.language_model
    debug = {}
    core = run_position_match(model, text, ROW, AUDIT, include_input_factorial=False, debug=debug)
    assert len(core["conditions"]) == len(CORE_CONDITIONS) == 26
    packed = {name: pack_intervention_state(debug[name], include_vector=name != "clean") for name in INTERVENTION_STATE_NAMES}
    debug.clear()
    states = {name: unpack_intervention_state(packed[name], torch.device("cpu")) for name in packed}
    split = run_position_match(
        model,
        text,
        ROW,
        AUDIT,
        include_input_factorial=True,
        prior_result=core,
        captured_states=states,
    )
    direct = run_position_match(model, text, ROW, AUDIT, include_input_factorial=True)
    assert len(split["conditions"]) == len(ALL_CONDITIONS) == 46
    assert split["conditions"] == direct["conditions"]
    assert split["stats"] == direct["stats"]
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def load_mutated_reader(transform):
    source = Path(__file__).resolve().parents[1].joinpath("scripts/mech_reader.py").read_text()
    if callable(transform):
        source = transform(source)
    else:
        old, new = transform
        assert source.count(old) == 1, old
        source = source.replace(old, new, 1)
    namespace = {}
    exec(compile(source, "mutated_mech_reader.py", "exec"), namespace)
    return namespace


def fixture_difference(left, right):
    for field in ("conditions", "stats"):
        for key in left[field]:
            if left[field][key] != right[field][key]:
                return f"{field}.{key}"
    return ""


def run_mutation(namespace, model, correct):
    try:
        got = namespace["run_position_match"](model, model.model.language_model, ROW, AUDIT, True)
    except Exception as error:
        return type(error).__name__ + ": " + str(error)[:80]
    difference = fixture_difference(got, correct)
    if difference:
        return "fixture mismatch " + difference
    return "MISSED"


def no_softcap_readout(hidden, positions, norm, lm_head, softcap):
    del softcap
    logits = lm_head(norm(hidden))
    batch = torch.arange(len(positions), device=hidden.device)
    position_index = torch.tensor(positions, device=hidden.device, dtype=torch.long)
    return logits[batch, position_index]


def test_mutation_fixture_catches_all_sixteen_faults():
    model, correct = run_real_fixture(include_input=True)
    exact_replacements = [
        ("wrong reader", ("replace_position(tensor, 2, position, donor)", "replace_position(tensor, 2, position + 1, donor)")),
        ("silent dropped reader", ("return args, dict(kwargs, shared_kv_states=private)", "return args, kwargs")),
        ("alias", ("private = type(sharing)(sharing)", "private = sharing")),
        (
            "miss final reader",
            (
                "for layer_index in READER_LAYERS:\n                handles.append(text.layers[layer_index].self_attn.register_forward_pre_hook(reader_hook, with_kwargs=True))",
                "for layer_index in (19, 24, 29):\n                handles.append(text.layers[layer_index].self_attn.register_forward_pre_hook(reader_hook, with_kwargs=True))",
            ),
        ),
        (
            "erase writer in F10",
            (
                'call(name + "10", edited, position, read=clean, writer_ref=donor, kv_ref=donor)',
                'call(name + "10", edited, position, write=clean, stage=WRITER_LAYER, read=clean, writer_ref=donor, kv_ref=donor)',
            ),
        ),
        (
            "wrong restoration donor",
            (
                'call(name + "01", edited, position, write=clean, stage=WRITER_LAYER, read=donor, writer_ref=zero, kv_ref=clean)',
                'call(name + "01", edited, position, write=clean, stage=WRITER_LAYER, read=clean, writer_ref=zero, kv_ref=clean)',
            ),
        ),
        (
            "P erased",
            (
                "if mixed is not None and layer_index <= INPUT_PATCH_LAST_LAYER:\n                    new_args[1] = replace_position",
                "if False:\n                    new_args[1] = replace_position",
            ),
        ),
        (
            "wrong R",
            (
                "if write is not None and layer_index == stage:\n                    new_args[0] = replace_position",
                "if write is not None and layer_index == stage and layer_index != 0:\n                    new_args[0] = replace_position",
            ),
        ),
        (
            "p15 omitted",
            (
                "if write is not None and layer_index == stage:\n                    new_args[0] = replace_position",
                "if write is not None and layer_index == stage and layer_index != 15:\n                    new_args[0] = replace_position",
            ),
        ),
        (
            "p15→14",
            (
                'call("p15" + letter, sequence, j, write=donor, stage=NULL_LAYER, ref=clean, kv_ref=clean)',
                'call("p15" + letter, sequence, j, write=donor, stage=WRITER_LAYER, ref=clean, kv_ref=clean)',
            ),
        ),
        (
            "double norm",
            (
                'manual = full_shape_softcap_readout(state["last"], [width - 1], norm, lm_head, softcap)[0].float()',
                'manual = full_shape_softcap_readout(norm(state["last"]), [width - 1], norm, lm_head, softcap)[0].float()',
            ),
        ),
        ("slice on wrong token", ("vector = logits[0, -1].float().clone()", "vector = logits[0, -2].float().clone()")),
        (
            "wrong noising donor in R10",
            (
                'call(name + "R10", sequence, position, write=donor, stage=0, read=clean, writer_ref=residual, kv_ref=residual)',
                'call(name + "R10", sequence, position, write=donor, stage=0, read=donor, writer_ref=residual, kv_ref=residual)',
            ),
        ),
    ]
    outcomes = {}
    for name, replacement in exact_replacements:
        namespace = load_mutated_reader(replacement)
        outcomes[name] = run_mutation(namespace, model, correct)
    key_only_source = (
        "                if part in active_parts:\n"
        "                    replaced_parts.append(replace_position(tensor, 2, position, donor))\n"
        "                else:\n"
        "                    replaced_parts.append(tensor)"
    )
    key_only_new = (
        "                if component == 0:\n"
        "                    replaced_parts.append(replace_position(tensor, 2, position, donor))\n"
        "                else:\n"
        "                    replaced_parts.append(tensor)"
    )
    namespace = load_mutated_reader((key_only_source, key_only_new))
    outcomes["key only"] = run_mutation(namespace, model, correct)

    namespace = load_mutated_reader((None, None)) if False else load_mutated_reader(lambda source: source)
    namespace["full_shape_softcap_readout"] = no_softcap_readout
    outcomes["no softcap"] = run_mutation(namespace, model, correct)

    namespace = load_mutated_reader(lambda source: source)
    original = namespace["slot_contrast"]
    namespace["slot_contrast"] = lambda conditions, suffix: -original(conditions, suffix)
    outcomes["t/r inversion in statistic"] = run_mutation(namespace, model, correct)

    ordered = [
        "wrong reader",
        "silent dropped reader",
        "key only",
        "alias",
        "miss final reader",
        "erase writer in F10",
        "wrong restoration donor",
        "P erased",
        "wrong R",
        "p15 omitted",
        "p15→14",
        "double norm",
        "no softcap",
        "slice on wrong token",
        "t/r inversion in statistic",
        "wrong noising donor in R10",
    ]
    for name in ordered:
        print(f"MUTATION {name}: {outcomes[name]}")
    assert len(outcomes) == 16
    assert "MISSED" not in outcomes.values()
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


class BareAdapterModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.ModuleDict({"tail": nn.Linear(1, 1)})
        self.lora_B = nn.ModuleDict({"tail": nn.Linear(1, 1)})
        self.disable_adapters = False
        self.active_adapters = ["tail"]
        self.merged = False


class BareAdapterModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = BareAdapterModule()


def test_adapter_context_fails_closed_without_disable_method():
    model = BareAdapterModel()
    with (
        pytest.raises(AdapterContextError, match="disable_adapter"),
        checked_adapter_context(model, "base", expected_targets=1),
    ):
        pass
    with (
        pytest.raises(AdapterContextError, match="unregistered"),
        checked_adapter_context(model, "ce", expected_targets=1),
    ):
        pass
    with (
        pytest.raises(AdapterContextError, match="expected 2 LoRA"),
        checked_adapter_context(model, "tail", expected_targets=2),
    ):
        pass


def test_locked_pair_files_are_present_and_hash_pinned():
    root = Path(__file__).resolve().parents[1] / "data/mech_r50"
    locked = load_locked_pairs(root)
    assert len(locked["preflight"]) == 16
    assert len(locked["test"]) == 126
    assert len({row["group"] for row, _audit in locked["test"]}) == 126
    assert sum(bool(audit["earlier"]) for _row, audit in locked["test"]) == 66
    assert sum(bool(audit.get("second_revealed")) for _row, audit in locked["test"]) == 42


def test_hook_cleanup_when_reader_observation_throws():
    source = (
        "check_tensor(actual[:, :, position], donor, \"reader destination vector is wrong\")",
        "check_tensor(actual[:, :, position], donor + 1, \"reader destination vector is wrong\")",
    )
    namespace = load_mutated_reader(source)
    model = tiny_reader_model()
    with pytest.raises(RuntimeError):
        namespace["run_position_match"](model, model.model.language_model, ROW, AUDIT, False)
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def test_checked_adapter_context_and_positive_anchor_on_tiny_peft():
    bare = tiny_reader_model()
    text = bare.model.language_model
    tokens = torch.tensor([ROW["x"]], dtype=torch.long)
    bare_logits = bare(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits.detach().clone()
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], init_lora_weights=True, bias="none")
    model = get_peft_model(bare, config, adapter_name="tail")
    model.set_adapter("tail")
    model.eval()
    for module in model.modules():
        if hasattr(module, "lora_B"):
            for adapter in module.lora_B:
                torch.nn.init.normal_(module.lora_B[adapter].weight, std=0.05)
    machine = verify_r50_adapter_machine(model, text, expected_targets=35)
    assert machine["lora_target_modules"] == 35
    anchor = verify_r50_adapter_anchor(bare_logits, model, tokens, expected_targets=35)
    assert anchor["passed"]
    assert anchor["enabled_max_abs_difference"] > 0
    with checked_adapter_context(model, "base", expected_targets=35):
        assert all(module.disable_adapters for module in model.modules() if hasattr(module, "lora_A"))
    assert not any(module.disable_adapters for module in model.modules() if hasattr(module, "lora_A"))
    with checked_adapter_context(model, "tail", expected_targets=35):
        assert all(module.active_adapters == ["tail"] for module in model.modules() if hasattr(module, "lora_A"))


def test_k_and_dk_are_independent_nonzero_statistics():
    conditions = {name: {"m": 0.0} for name in CORE_CONDITIONS}
    for name, value in {
        "jt": 5.0,
        "jr": 2.0,
        "kt": 1.0,
        "kr": -1.0,
        "jt10": 4.0,
        "jr10": 3.0,
        "kt10": 0.5,
    }.items():
        conditions[name]["m"] = value
    stats = calculate_position_stats(conditions, include_input_factorial=False)
    assert stats["J"] == pytest.approx(3.0)
    assert stats["K"] == pytest.approx(2.0)
    assert stats["S"] == pytest.approx(1.0)
    assert stats["DJ"] == pytest.approx(2.0)
    assert stats["DK"] == pytest.approx(1.5)
    assert stats["D"] == pytest.approx(stats["DJ"] - stats["DK"])


def test_ported_reader_function_identity_is_explicit_after_setup():
    assert run_position_match is mech_reader.run_position_match
    assert calculate_position_stats is mech_reader.calculate_position_stats


def test_testmask_pin_is_exact():
    assert PAIR49_INPUT_SHA256["test_no_near_mask"] == "d5f062443b8c5a01ffc2c7f8ccccb6ecf1c74b23be385fb80a28578564baa2d2"


def test_clean_and_hinted_readout_parity_cover_a_329_token_row():
    row = copy.deepcopy(ROW)
    row["x"] = (ROW["x"] * 20)[:329]
    model = tiny_reader_model()
    text = model.model.language_model
    norm, lm_head = readout_modules(model)
    measured = measure_pair_readout_parity(model, text, row, AUDIT, norm, lm_head, 30.0)
    assert measured["length"] == 329
    assert set(measured["prompts"]) == {"clean", "jt"}
    assert all(result["passed"] for result in measured["prompts"].values())
    assert all(result["full_vs_native_max_abs"] <= 0.0001 for result in measured["prompts"].values())
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def test_reader_split_probe_runs_per_reader_and_part_measurements_on_tail_rows():
    model = tiny_reader_model()
    text = model.model.language_model
    debug = {}
    core = run_position_match(model, text, ROW, AUDIT, include_input_factorial=False, debug=debug)
    packed = {name: pack_intervention_state(debug[name], include_vector=name != "clean") for name in INTERVENTION_STATE_NAMES}
    debug.clear()
    result = run_reader_split_probe(model, text, [(ROW, AUDIT)], [core], [packed])
    assert result["example_forwards"] == len(READER_SPLIT_MEASUREMENT_PLAN) == 12
    row = result["rows"][0]
    assert set(row["conditions"]) == set(READER_SPLIT_CONDITIONS)
    assert len(row["conditions"]) == 12
    for layer in (19, 24, 29, 34):
        assert f"J_reader{layer}" in row["stats"]
        assert f"reader{layer}_loss" in row["stats"]
    for part in ("k", "v"):
        assert f"J_{part}_only_clean" in row["stats"]
        assert f"{part}_only_loss" in row["stats"]
    assert row["stats"]["DJ_all_readers_clean"] == pytest.approx(core["stats"]["DJ"])
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def make_pinned_shape_adapter_model():
    pattern = r".*language_model\.layers\.(1[0-4]|[0-9])\..*\.(k_proj|v_proj)$|.*\.(q_proj|o_proj|gate_proj|up_proj|down_proj)$"
    model = get_peft_model(
        tiny_reader_model(),
        LoraConfig(r=16, lora_alpha=32, target_modules=pattern, init_lora_weights=True, bias="none"),
        adapter_name="tail",
    )
    for module in model.modules():
        if hasattr(module, "lora_A"):
            torch.nn.init.normal_(module.lora_A["tail"].weight, std=0.02)
            torch.nn.init.normal_(module.lora_B["tail"].weight, std=0.02)
    return model


def write_adapter_artifact(model, directory):
    directory.mkdir(parents=True)
    save_file(get_peft_model_state_dict(model, adapter_name="tail"), str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "bias": "none"}), encoding="utf-8")
    return directory


def test_adapter_tensor_verification_compares_every_factor_and_rejects_mutations(tmp_path):
    model = make_pinned_shape_adapter_model()
    adapter_dir = write_adapter_artifact(model, tmp_path / "adapter")
    verified = verify_r50_adapter_tensors(model, adapter_dir)
    assert verified["compared_factors"] == 410
    assert verified["projection_counts"]["q_proj"] == 35
    assert verified["projection_counts"]["k_proj"] == 15

    target = next(module for module in model.modules() if hasattr(module, "lora_A"))
    del target.lora_A["tail"]
    with pytest.raises(AdapterContextError, match="missing or extra LoRA factor pair"):
        verify_r50_adapter_tensors(model, adapter_dir)

    model = make_pinned_shape_adapter_model()
    target = next(module for module in model.modules() if hasattr(module, "lora_A"))
    target.scaling["tail"] = 0.0
    with pytest.raises(AdapterContextError, match="scaling mismatch"):
        verify_r50_adapter_tensors(model, adapter_dir)


def test_nonfinite_hidden_state_fails_independent_fp32_readout():
    model = tiny_reader_model()
    norm, lm_head = readout_modules(model)
    hidden = torch.zeros(1, len(ROW["x"]), 8)
    hidden[0, 0, 0] = float("nan")
    with pytest.raises(ReaderParityError, match="nonfinite hidden"):
        fp32_readout_difference(hidden, norm, lm_head, 30.0)


def test_tensor_identity_rejects_signed_zero_and_nonfinite_values():
    with pytest.raises(RuntimeError, match="byte identity"):
        check_tensor(torch.tensor([0.0]), torch.tensor([-0.0]), "byte identity")
    with pytest.raises(RuntimeError, match="byte identity"):
        check_tensor(torch.tensor([float("nan")]), torch.tensor([float("nan")]), "byte identity")
