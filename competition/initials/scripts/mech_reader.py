"""Same-initial position exchange with checked late-reader replacement."""

import math
from collections import Counter
from typing import Any

import torch

from competition.initials.evaluation.jsonl import sha256_text
from competition.initials.scripts.mech_causal import (
    BF16_PARITY_TOLERANCE,
    CONTROL_TOLERANCE,
    FP32_PARITY_TOLERANCE,
    full_shape_softcap_readout,
    readout_modules,
    readout_shape_difference,
    sliced_softcap_readout,
)

READER_LAYERS = (19, 24, 29, 34)
FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"
WRITER_LAYER = 14
NULL_LAYER = 15
INPUT_PATCH_LAST_LAYER = 13
EXPECTED_LAYER_COUNT = 35
CORE_CONDITIONS = (
    "clean",
    "repeat",
    "identity",
    "sham",
    "p14t",
    "p14r",
    "p15t",
    "p15r",
    "jt",
    "jt10",
    "jt00",
    "jt01",
    "jr",
    "jr10",
    "jr00",
    "jr01",
    "kt",
    "kt10",
    "kt00",
    "kt01",
    "kr",
    "kr10",
    "kr00",
    "kr01",
    "tr",
    "rt",
)
INPUT_CONDITIONS = tuple(
    f"{location}{letter}{suffix}"
    for location in ("j", "k")
    for letter in ("t", "r")
    for suffix in ("R", "R10", "P", "P10", "RP")
)
ALL_CONDITIONS = CORE_CONDITIONS + INPUT_CONDITIONS
PAIR49_INPUT_SHA256 = {
    "preflight_rows": "89bb3cb1b50acdbe8e9d1590d71e5d993dfff831355ccf08559ebd165f2c5cca",
    "preflight_audit": "15954144161213589c5adb8934db83be8f75fb54542d37d461ba000fc10a471d",
    "test_rows": "987b776754b53a8d99fd2f479b33e26a54e806630678f3e4775170d56e892533",
    "test_audit": "7906d8870347a0387b6091898228458bafe53ef4edd059ec185ba67041038002",
    "test_no_near_mask": "d5f062443b8c5a01ffc2c7f8ccccb6ecf1c74b23be385fb80a28578564baa2d2",
}


class ReaderValidationError(ValueError):
    """A locked row, model topology or intervention contract is invalid."""


class ReaderHookError(RuntimeError):
    """A capture, replacement or observing hook did not behave exactly as required."""


class ReaderParityError(RuntimeError):
    """The full-shape readout does not reproduce native logits."""


class ReaderDeadlineExceeded(RuntimeError):
    """The internal stop fired before a reader forward."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReaderValidationError(message)


def require_hook(condition: bool, message: str) -> None:
    if not condition:
        raise ReaderHookError(message)


def check_tensor(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    require_hook(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.device == expected.device
        and bool(torch.isfinite(actual).all())
        and bool(torch.isfinite(expected).all())
        and torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)),
        label,
    )


def replace_position(tensor: torch.Tensor, axis: int, position: int, value: torch.Tensor) -> torch.Tensor:
    old = tensor.select(axis, position)
    require_hook(
        old.shape == value.shape and old.dtype == value.dtype and old.device == value.device,
        "replacement source shape, dtype or device mismatch",
    )
    replaced = tensor.clone()
    replaced.select(axis, position).copy_(value)
    return replaced


def token_sequence_sha256(sequence: list[int]) -> str:
    return sha256_text(",".join(str(int(token)) for token in sequence))


def validate_pair_row(row: dict[str, Any], audit: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    try:
        j, true_token = row["true"]
        rival_j, rival_token = row["rival"]
        decoy = audit["decoy_pos"]
        sham_position, sham_token = row["sham"]
        sequence = row["x"]
        gold_id = row["gold_id"]
        rival_id = row["rival_id"]
    except (KeyError, TypeError, ValueError) as error:
        raise ReaderValidationError(f"locked row {row.get('id', '<missing>')} does not have the required schema") from error
    require(
        row.get("id") == audit.get("id") and j == rival_j == audit.get("truepos") and bool(row.get("prompt_hash_ok")),
        "row identifier, source position or prompt hash check failed",
    )
    require(isinstance(sequence, list) and len(sequence) >= 3 and all(type(token) is int for token in sequence), "token sequence schema")
    require(
        all(type(position) is int and 0 <= position < len(sequence) - 1 for position in (j, decoy, sham_position))
        and j != decoy
        and sham_position != j,
        "source, decoy or sham position is invalid",
    )
    require(
        bool(audit.get("earlier")) == (decoy < j)
        and type(true_token) is int
        and type(rival_token) is int
        and type(sham_token) is int
        and true_token != rival_token
        and sequence[j] == sequence[decoy]
        and sequence[j] not in (true_token, rival_token)
        and sequence[sham_position] != sham_token,
        "token identity, direction or sham edit is invalid",
    )
    require(
        type(gold_id) is int
        and type(rival_id) is int
        and gold_id != rival_id
        and sham_token not in (gold_id, rival_id)
        and not {gold_id, rival_id} & (set(sequence) | {true_token, rival_token}),
        "gold, rival or copied token identifiers are invalid",
    )
    return int(j), int(decoy), int(true_token), int(rival_token), int(gold_id), int(rival_id)


def validate_reader_topology(model: Any, text: Any) -> None:
    require(not model.training and not text.training, "model and text trunk must be in eval mode")
    require(len(text.layers) == EXPECTED_LAYER_COUNT, "unexpected decoder layer count")
    readers = tuple(
        index
        for index, layer in enumerate(text.layers)
        if layer.self_attn.is_kv_shared_layer and layer.self_attn.layer_type == FULL_ATTENTION
    )
    require(readers == READER_LAYERS, "unexpected full-attention late-reader topology")
    stores = [index for index, layer in enumerate(text.layers) if layer.self_attn.store_full_length_kv]
    require(stores == [13, 14], "unexpected full-length key-value store topology")
    require(text.layers[WRITER_LAYER].self_attn.layer_type == FULL_ATTENTION, "writer block is not full attention")
    require(float(text.config.final_logit_softcapping) == 30.0, "unexpected final logit softcap")


def vocabulary_metrics(logits: torch.Tensor, gold_id: int, rival_id: int, sequence_sha256: str) -> dict[str, Any]:
    require(logits.ndim == 1 and bool(torch.isfinite(logits).all()), "prediction logits are not a finite vocabulary vector")
    log_z = torch.logsumexp(logits, dim=0)
    gold = logits[gold_id]
    rival = logits[rival_id]
    return {
        "m": float(gold - rival),
        "gold": float(gold),
        "rival": float(rival),
        "logZ": float(log_z),
        "lp_gold": float(gold - log_z),
        "lp_rival": float(rival - log_z),
        "rank_g": 1 + int((logits > gold).sum()),
        "ties_g": int((logits == gold).sum()),
        "rank_r": 1 + int((logits > rival).sum()),
        "ties_r": int((logits == rival).sum()),
        "sequence_sha256": sequence_sha256,
    }


def slot_contrast(conditions: dict[str, dict[str, Any]], suffix: str) -> float:
    return float(
        conditions["jt" + suffix]["m"]
        - conditions["jr" + suffix]["m"]
        - conditions["kt" + suffix]["m"]
        + conditions["kr" + suffix]["m"]
    )


def calculate_position_stats(conditions: dict[str, dict[str, Any]], include_input_factorial: bool = True) -> dict[str, float]:
    expected = set(ALL_CONDITIONS if include_input_factorial else CORE_CONDITIONS)
    require(set(conditions) == expected, "condition keys do not match the registered design")
    for name, metrics in conditions.items():
        require(isinstance(metrics.get("m"), int | float) and math.isfinite(float(metrics["m"])), f"nonfinite margin in {name}")
    s11 = slot_contrast(conditions, "")
    s10 = slot_contrast(conditions, "10")
    s00 = slot_contrast(conditions, "00")
    s01 = slot_contrast(conditions, "01")
    j11 = float(conditions["jt"]["m"] - conditions["jr"]["m"])
    j10 = float(conditions["jt10"]["m"] - conditions["jr10"]["m"])
    k11 = float(conditions["kt"]["m"] - conditions["kr"]["m"])
    k10 = float(conditions["kt10"]["m"] - conditions["kr10"]["m"])
    dj = j11 - j10
    dk = k11 - k10
    stats = {
        "J": j11,
        "DJ": dj,
        "K": k11,
        "DK": dk,
        "S": s11,
        "D": dj - dk,
        "exchange": float(conditions["tr"]["m"] - conditions["rt"]["m"]),
        "immediate": s10 - s00,
        "late_only": s01 - s00,
        "total": s11 - s00,
        "interaction": s11 - s10 - s01 + s00,
    }
    if include_input_factorial:
        residual = slot_contrast(conditions, "R")
        per_layer = slot_contrast(conditions, "P")
        residual_reader_loss = residual - slot_contrast(conditions, "R10")
        per_layer_reader_loss = per_layer - slot_contrast(conditions, "P10")
        stats.update(
            {
                "R": residual,
                "P": per_layer,
                "interaction_RP": s11 - residual - per_layer,
                "DR": residual_reader_loss,
                "DP": per_layer_reader_loss,
                "PLE_conditional": stats["D"] - residual_reader_loss,
                "interaction_read": stats["D"] - residual_reader_loss - per_layer_reader_loss,
            }
        )
    return stats


INTERVENTION_STATE_NAMES = ("clean", "jt", "jr", "kt", "kr")
READER_PARTS = ("k", "v")
READER_SPLIT_MEASUREMENT_PLAN = tuple(
    {
        "name": f"{cue}10r{reader}",
        "cue": cue,
        "readers": (reader,),
        "parts": READER_PARTS,
    }
    for reader in READER_LAYERS
    for cue in ("jt", "jr")
) + tuple(
    {
        "name": f"{cue}10{part}",
        "cue": cue,
        "readers": READER_LAYERS,
        "parts": (part,),
    }
    for part in READER_PARTS
    for cue in ("jt", "jr")
)
READER_SPLIT_CONDITIONS = tuple(spec["name"] for spec in READER_SPLIT_MEASUREMENT_PLAN)


def validate_reader_selection(readers: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    try:
        selected = tuple(int(reader) for reader in readers)
    except (TypeError, ValueError) as error:
        raise ReaderValidationError("reader selection must contain integer layer indices") from error
    require(bool(selected) and len(set(selected)) == len(selected), "reader selection must be nonempty and unique")
    require(all(reader in READER_LAYERS for reader in selected), "reader selection is outside the registered late readers")
    return selected


def validate_reader_parts(parts: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    try:
        selected = tuple(str(part) for part in parts)
    except (TypeError, ValueError) as error:
        raise ReaderValidationError("reader parts must be key, value or both") from error
    require(bool(selected) and len(set(selected)) == len(selected), "reader parts must be nonempty and unique")
    require(all(part in READER_PARTS for part in selected), "reader parts must be drawn from key and value")
    return selected


def _tensor_tree_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, tuple):
        return tuple(_tensor_tree_cpu(item) for item in value)
    return value


def _tensor_tree_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_tensor_tree_to_device(item, device) for item in value)
    return value


def pack_intervention_state(state: dict[Any, Any], include_vector: bool = True) -> dict[Any, Any]:
    packed = {}
    for key, value in state.items():
        wanted = isinstance(key, tuple) and (
            (len(key) == 3 and key[0] in {"r", "p"}) or (len(key) == 2 and key[0] == "kv")
        )
        if key == "writer" or (include_vector and key == "v"):
            wanted = True
        if wanted:
            packed[key] = _tensor_tree_cpu(value)
    return packed


def unpack_intervention_state(state: dict[Any, Any], device: torch.device) -> dict[Any, Any]:
    return {key: _tensor_tree_to_device(value, device) for key, value in state.items()}


@torch.inference_mode()
def measure_readout_parity(
    model: Any,
    text: Any,
    tokens: torch.Tensor,
    norm: Any,
    lm_head: Any,
    softcap: float,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    """Measure numerical readout parity on one prompt without scoring any outcome."""
    validate_reader_topology(model, text)
    require(tokens.ndim == 2 and tokens.shape[0] == 1 and tokens.shape[1] >= 3, "parity prompt must be one sequence")
    width = int(tokens.shape[1])
    captured = []
    handle = None

    def capture_last(module: Any, args: tuple[Any, ...], output: Any) -> None:
        del module, args
        tensor = output if isinstance(output, torch.Tensor) else output[0]
        captured.append(tensor.clone())

    try:
        handle = text.layers[-1].register_forward_hook(capture_last)
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise ReaderDeadlineExceeded("internal stop reached before a readout-parity forward")
        output = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            use_cache=False,
            logits_to_keep=0,
            output_attentions=False,
            output_hidden_states=False,
        )
    finally:
        if handle is not None:
            handle.remove()
    require_hook(len(captured) == 1, "parity capture hook did not fire exactly once")
    logits = output.logits
    require_hook(logits.shape[:2] == (1, width), "native parity logits do not cover the full sequence")
    hidden = captured[0]
    positions = [width - 1]
    full = full_shape_softcap_readout(hidden, positions, norm, lm_head, softcap)[0].float()
    sliced = sliced_softcap_readout(hidden, positions, norm, lm_head, softcap)[0].float()
    native = logits[0, -1].float().clone()
    require_hook(
        bool(torch.isfinite(native).all()) and native.numel() == int(text.config.vocab_size),
        "native parity logits are not finite over the expected vocabulary",
    )
    full_vs_native = float((full - native).abs().max().detach().cpu().item())
    sliced_vs_full = float((sliced - full).abs().max().detach().cpu().item())
    require_hook(math.isfinite(full_vs_native) and math.isfinite(sliced_vs_full), "nonfinite readout parity difference")
    tolerance = BF16_PARITY_TOLERANCE if hidden.dtype == torch.bfloat16 else FP32_PARITY_TOLERANCE
    return {
        "full_vs_native_max_abs": full_vs_native,
        "sliced_vs_full_max_abs": sliced_vs_full,
        "dtype": str(hidden.dtype).removeprefix("torch."),
        "tolerance": tolerance,
        "passed": bool(full_vs_native <= tolerance),
    }


@torch.inference_mode()
def measure_pair_readout_parity(
    model: Any,
    text: Any,
    row: dict[str, Any],
    audit: dict[str, Any],
    norm: Any,
    lm_head: Any,
    softcap: float,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    """Measure clean and true-cue readout parity for one locked row, with no outcome metrics."""
    j, _decoy, true_token, _rival_token, _gold_id, _rival_id = validate_pair_row(row, audit)
    device = text.embed_tokens.weight.device
    clean_tokens = torch.tensor([row["x"]], device=device, dtype=torch.long)
    hinted_tokens = clean_tokens.clone()
    hinted_tokens[0, j] = true_token
    return {
        "id": str(row["id"]),
        "group": str(row["group"]),
        "length": int(clean_tokens.shape[1]),
        "row_sha256": token_sequence_sha256(row["x"]),
        "prompts": {
            "clean": measure_readout_parity(model, text, clean_tokens, norm, lm_head, softcap, deadline_exceeded),
            "jt": measure_readout_parity(model, text, hinted_tokens, norm, lm_head, softcap, deadline_exceeded),
        },
    }


@torch.inference_mode()
def run_position_match(
    model: Any,
    text: Any,
    row: dict[str, Any],
    audit: dict[str, Any],
    include_input_factorial: bool = True,
    debug: dict[str, Any] | None = None,
    prior_result: dict[str, Any] | None = None,
    captured_states: dict[str, dict[Any, Any]] | None = None,
    measurement_plan: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    audit_hinted_parity: bool = True,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    """Run one locked dialogue through the registered exchange design or a checked measurement plan."""
    j, decoy, true_token, rival_token, gold_id, rival_id = validate_pair_row(row, audit)
    validate_reader_topology(model, text)
    measurement_mode = measurement_plan is not None
    if measurement_mode:
        require(not include_input_factorial and prior_result is None, "reader-split measurements cannot mix registered passes")
        require(isinstance(measurement_plan, tuple | list) and bool(measurement_plan), "reader-split measurement plan is empty")
        require(captured_states is not None, "reader-split measurements require captured states")
        require(set(captured_states) == set(INTERVENTION_STATE_NAMES), "reader-split captured states are incomplete")
    if prior_result is not None:
        require(include_input_factorial and captured_states is not None, "input-only continuation requires captured states")
        require(prior_result.get("id") == row.get("id"), "input-only continuation row mismatch")
        require(set(prior_result.get("conditions", {})) == set(CORE_CONDITIONS), "input-only continuation requires a complete core row")
    norm, lm_head = readout_modules(model)
    sequence = torch.tensor([row["x"]], device=text.embed_tokens.weight.device, dtype=torch.long)
    width = int(sequence.shape[1])
    positions = (j, decoy)
    conditions: dict[str, dict[str, Any]] = {}
    controls: dict[str, float] = {}
    if prior_result is not None:
        conditions.update({name: dict(metrics) for name, metrics in prior_result["conditions"].items()})
        controls.update({name: float(value) for name, value in prior_result.get("controls", {}).items()})

    def call(
        name: str,
        tokens: torch.Tensor,
        position: int,
        *,
        write: dict[Any, torch.Tensor] | None = None,
        read: dict[Any, tuple[torch.Tensor, torch.Tensor]] | None = None,
        stage: int | None = None,
        mixed: dict[Any, torch.Tensor] | None = None,
        keep: bool = False,
        ref: dict[str, Any] | None = None,
        writer_ref: dict[str, Any] | None = None,
        kv_ref: dict[str, Any] | None = None,
        audit_head: bool = False,
        readers: tuple[int, ...] | list[int] = READER_LAYERS,
        parts: tuple[str, ...] | list[str] = READER_PARTS,
    ) -> dict[str, Any]:
        active_readers = validate_reader_selection(readers)
        active_parts = validate_reader_parts(parts)
        state: dict[Any, Any] = {}
        handles = []
        count: Counter[int | str] = Counter()
        require_hook(name not in conditions and tokens.shape == sequence.shape, "duplicate or mis-shaped condition")

        def check_write(layer_index: int):
            def observe(module: Any, args: tuple[Any, ...]) -> None:
                del module
                before = state.pop(("before", layer_index))
                count[300 + layer_index] += 1
                for slot, tag, donor in ((0, "r", write), (1, "p", mixed)):
                    active = (tag == "r" and stage == layer_index and write is not None) or (
                        tag == "p" and mixed is not None and layer_index <= INPUT_PATCH_LAST_LAYER
                    )
                    old, new = before[slot], args[slot]
                    if active:
                        require_hook(old is not new and new.data_ptr() != old.data_ptr(), "write mutated the source in place")
                        check_tensor(old[:, :position], new[:, :position], "write changed tokens left of the source")
                        check_tensor(old[:, position + 1 :], new[:, position + 1 :], "write changed tokens right of the source")
                        check_tensor(new[:, position], donor[tag, layer_index, position], "write used the wrong source vector")
                        if stage == NULL_LAYER:
                            require_hook(not torch.equal(old[:, position], new[:, position]), "vacuous block-15 control")
                    else:
                        require_hook(old is new, "unexpected second write")

            return observe

        def decoder_hook(layer_index: int):
            def hook(module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                del module
                count[layer_index] += 1
                require_hook(len(args) >= 2, "decoder layer did not receive residual and per-layer inputs")
                hidden = args[0]
                per_layer_input = args[1]
                require_hook(
                    isinstance(hidden, torch.Tensor) and hidden.shape[:2] == (1, width),
                    "unexpected residual shape or sequence slice",
                )
                require_hook(
                    isinstance(per_layer_input, torch.Tensor) and per_layer_input.shape[:2] == (1, width),
                    "unexpected per-layer input shape or sequence slice",
                )
                if layer_index == NULL_LAYER:
                    state["writer"] = hidden.clone()
                if keep and layer_index in (0, WRITER_LAYER, NULL_LAYER):
                    for source_position in positions:
                        state["r", layer_index, source_position] = hidden[:, source_position].clone()
                if layer_index in inspect_at:
                    state["before", layer_index] = args[:2]
                new_args = list(args)
                if keep and layer_index <= INPUT_PATCH_LAST_LAYER:
                    for source_position in positions:
                        state["p", layer_index, source_position] = per_layer_input[:, source_position].clone()
                if write is not None and layer_index == stage:
                    new_args[0] = replace_position(hidden, 1, position, write["r", layer_index, position])
                if mixed is not None and layer_index <= INPUT_PATCH_LAST_LAYER:
                    new_args[1] = replace_position(per_layer_input, 1, position, mixed["p", layer_index, position])
                return tuple(new_args)

            return hook

        def reader_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
            layer_index = module.layer_idx
            count[100 + layer_index] += 1
            require_hook(
                kwargs.get("past_key_values") is None and kwargs.get("cache") is None and module.layer_type == FULL_ATTENTION,
                "reader cache or attention mode is invalid",
            )
            sharing = kwargs.get("shared_kv_states")
            require_hook(sharing is not None and FULL_ATTENTION in sharing, "missing full-attention shared store")
            source = sharing[FULL_ATTENTION]
            require_hook(
                len(source) == 2
                and all(tensor.ndim == 4 and tensor.shape[:3] == (1, 1, width) for tensor in source),
                "shared key-value tensor shape is invalid",
            )
            for source_position in positions:
                pair = tuple(tensor[:, :, source_position, :].clone() for tensor in source)
                if layer_index == READER_LAYERS[0]:
                    state["kv", source_position] = pair
                for actual, expected in zip(pair, state["kv", source_position], strict=True):
                    check_tensor(actual, expected, "shared key-value tape changed between readers")
            replace_here = read is not None and layer_index in active_readers
            if not replace_here:
                return None
            private = type(sharing)(sharing)
            replaced_parts = []
            for component, (tensor, donor) in enumerate(zip(source, read["kv", position], strict=True)):
                part = "k" if component == 0 else "v"
                if part in active_parts:
                    replaced_parts.append(replace_position(tensor, 2, position, donor))
                else:
                    replaced_parts.append(tensor)
            private[FULL_ATTENTION] = tuple(replaced_parts)
            require_hook(
                private[SLIDING_ATTENTION] is sharing[SLIDING_ATTENTION],
                "reader replacement altered the sliding-store reference",
            )
            require_hook(
                private is not sharing and private[FULL_ATTENTION] is not sharing[FULL_ATTENTION],
                "reader replacement mutated the shared state",
            )
            state["check", layer_index] = (sharing, source)
            return args, dict(kwargs, shared_kv_states=private)

        def observing_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            del args
            layer_index = module.layer_idx
            sharing, source = state.pop(("check", layer_index))
            replaced = kwargs["shared_kv_states"]
            require_hook(
                sharing is not replaced
                and sharing[FULL_ATTENTION] is source
                and sharing[SLIDING_ATTENTION] is replaced[SLIDING_ATTENTION],
                "observing hook found a shared-store alias",
            )
            for component, (actual, original, donor) in enumerate(zip(replaced[FULL_ATTENTION], source, read["kv", position], strict=True)):
                part = "k" if component == 0 else "v"
                if part in active_parts:
                    check_tensor(actual[:, :, position], donor, "reader destination vector is wrong")
                    check_tensor(actual[:, :, :position], original[:, :, :position], "reader changed a left neighbor")
                    check_tensor(actual[:, :, position + 1 :], original[:, :, position + 1 :], "reader changed a right neighbor")
                else:
                    check_tensor(actual, original, "inactive reader key or value changed")
            count[200 + layer_index] += 1

        def capture_last(module: Any, args: tuple[Any, ...], output: Any) -> None:
            del module, args
            count["out"] += 1
            tensor = output if isinstance(output, torch.Tensor) else output[0]
            state["last"] = tensor.clone()

        inspect_at = set(range(INPUT_PATCH_LAST_LAYER + 1)) if mixed is not None else set()
        if stage is not None:
            inspect_at.add(stage)
        use = {WRITER_LAYER, NULL_LAYER}
        if write is not None:
            use.add(int(stage))
        if keep or mixed is not None:
            use.update(range(INPUT_PATCH_LAST_LAYER + 1))
        try:
            for layer_index in sorted(use):
                handles.append(text.layers[layer_index].register_forward_pre_hook(decoder_hook(layer_index)))
            for layer_index in sorted(inspect_at):
                handles.append(text.layers[layer_index].register_forward_pre_hook(check_write(layer_index)))
            for layer_index in READER_LAYERS:
                handles.append(text.layers[layer_index].self_attn.register_forward_pre_hook(reader_hook, with_kwargs=True))
            if read is not None:
                for layer_index in active_readers:
                    handles.append(text.layers[layer_index].self_attn.register_forward_pre_hook(observing_hook, with_kwargs=True))
            if audit_head:
                handles.append(text.layers[-1].register_forward_hook(capture_last))
            if callable(deadline_exceeded) and bool(deadline_exceeded()):
                raise ReaderDeadlineExceeded("internal stop reached before a reader forward")
            output = model(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                use_cache=False,
                logits_to_keep=0,
                output_attentions=False,
                output_hidden_states=False,
            )
            logits = output.logits
            expected = Counter(
                [300 + layer_index for layer_index in inspect_at]
                + list(use)
                + [100 + layer_index for layer_index in READER_LAYERS]
                + (["out"] if audit_head else [])
                + ([200 + layer_index for layer_index in active_readers] if read is not None else [])
            )
            require_hook(count == expected, f"hook coverage mismatch: expected {expected}, got {count}")
            require_hook(logits.shape[:2] == (1, width), "native logits do not cover the full sequence")
            vector = logits[0, -1].float().clone()
            require_hook(
                bool(torch.isfinite(vector).all()) and vector.numel() == int(text.config.vocab_size),
                "prediction logits are not finite over the expected vocabulary",
            )
            if audit_head:
                softcap = float(text.config.final_logit_softcapping)
                manual = full_shape_softcap_readout(state["last"], [width - 1], norm, lm_head, softcap)[0].float()
                parity_error = float((manual - vector).abs().max().item())
                shape_difference = readout_shape_difference(state["last"], [width - 1], norm, lm_head, softcap)
                controls[name + "-parity"] = parity_error
                controls[name + "-shape-diff"] = shape_difference
                tolerance = BF16_PARITY_TOLERANCE if state["last"].dtype == torch.bfloat16 else FP32_PARITY_TOLERANCE
                if not math.isfinite(parity_error) or not math.isfinite(shape_difference):
                    raise ReaderParityError("nonfinite full-shape readout or sliced-shape diagnostic")
                if parity_error > tolerance:
                    raise ReaderParityError(f"full-shape readout error {parity_error} exceeds {tolerance}")
            if writer_ref is not None:
                check_tensor(state["writer"], writer_ref["writer"], "reader replacement changed the writer output")
            if kv_ref is not None:
                for actual, expected_kv in zip(state["kv", position], kv_ref["kv", position], strict=True):
                    check_tensor(actual, expected_kv, "incorrect writer source key or value")
            if ref is not None:
                closure_error = float((vector - ref["v"]).abs().max().item())
                margin_error = abs(float((vector[gold_id] - vector[rival_id]) - (ref["v"][gold_id] - ref["v"][rival_id])))
                controls[name] = closure_error
                require_hook(
                    closure_error <= CONTROL_TOLERANCE and margin_error <= CONTROL_TOLERANCE,
                    "failed closure or null control on " + name,
                )
            state["v"] = vector
            sequence_hash = token_sequence_sha256([int(token) for token in tokens[0].tolist()])
            conditions[name] = vocabulary_metrics(vector, gold_id, rival_id, sequence_hash)
            if debug is not None:
                debug[name] = state
            return state
        finally:
            for handle in handles:
                handle.remove()

    intervention_states: dict[str, dict[Any, Any]] = {}
    sham_position, sham_token = row["sham"]
    if measurement_mode:
        intervention_states = captured_states or {}
        clean = intervention_states["clean"]
        for spec in measurement_plan:
            require(isinstance(spec, dict), "reader-split measurement entries must be objects")
            name = str(spec.get("name", ""))
            cue = str(spec.get("cue", ""))
            require(bool(name) and len(cue) == 2 and cue[0] in {"j", "k"} and cue[1] in {"t", "r"}, "invalid reader-split measurement")
            position = j if cue[0] == "j" else decoy
            token = true_token if cue[1] == "t" else rival_token
            edited = sequence.clone()
            edited[0, position] = token
            donor = intervention_states[cue]
            call(
                name,
                edited,
                position,
                read=clean,
                writer_ref=donor,
                kv_ref=donor,
                readers=spec.get("readers", READER_LAYERS),
                parts=spec.get("parts", READER_PARTS),
            )
    elif prior_result is None:
        clean = call("clean", sequence, j, keep=True, audit_head=True)
        intervention_states["clean"] = clean
        call("repeat", sequence, j, ref=clean)
        call("identity", sequence, j, write=clean, stage=0, mixed=clean, read=clean, ref=clean, writer_ref=clean, kv_ref=clean)
        sham_tokens = sequence.clone()
        sham_tokens[0, sham_position] = sham_token
        call("sham", sham_tokens, j)

        for location, position in (("j", j), ("k", decoy)):
            for letter, token in (("t", true_token), ("r", rival_token)):
                name = location + letter
                edited = sequence.clone()
                edited[0, position] = token
                donor = call(name, edited, position, keep=True, audit_head=name == "jt" and audit_hinted_parity)
                intervention_states[name] = donor
                call(name + "10", edited, position, read=clean, writer_ref=donor, kv_ref=donor)
                zero = call(name + "00", edited, position, write=clean, stage=WRITER_LAYER, kv_ref=clean)
                call(name + "01", edited, position, write=clean, stage=WRITER_LAYER, read=donor, writer_ref=zero, kv_ref=clean)
                if location == "j":
                    call("p14" + letter, sequence, j, write=donor, stage=WRITER_LAYER, kv_ref=donor)
                    call("p15" + letter, sequence, j, write=donor, stage=NULL_LAYER, ref=clean, kv_ref=clean)

        simultaneous_tr = sequence.clone()
        simultaneous_rt = sequence.clone()
        simultaneous_tr[0, j] = true_token
        simultaneous_rt[0, decoy] = true_token
        simultaneous_tr[0, decoy] = rival_token
        simultaneous_rt[0, j] = rival_token
        require(
            torch.equal(simultaneous_tr.sort().values, simultaneous_rt.sort().values),
            "simultaneous exchanges do not preserve the token multiset",
        )
        call("tr", simultaneous_tr, j)
        call("rt", simultaneous_rt, j)
    else:
        intervention_states = captured_states
        clean = intervention_states["clean"]

    if include_input_factorial and not measurement_mode:
        for location, position in (("j", j), ("k", decoy)):
            for letter in ("t", "r"):
                name = location + letter
                donor = intervention_states[name]
                residual = call(name + "R", sequence, position, write=donor, stage=0)
                call(name + "R10", sequence, position, write=donor, stage=0, read=clean, writer_ref=residual, kv_ref=residual)
                per_layer = call(name + "P", sequence, position, mixed=donor)
                call(name + "P10", sequence, position, mixed=donor, read=clean, writer_ref=per_layer, kv_ref=per_layer)
                call(name + "RP", sequence, position, write=donor, stage=0, mixed=donor, ref=donor, kv_ref=donor)

    if measurement_mode:
        expected_conditions = {str(spec["name"]) for spec in measurement_plan}
        require(set(conditions) == expected_conditions, "reader-split condition count or names do not match the measurement plan")
        stats = {}
    else:
        expected_conditions = set(ALL_CONDITIONS if include_input_factorial else CORE_CONDITIONS)
        require(set(conditions) == expected_conditions, "condition count or names do not match the registered design")
        stats = calculate_position_stats(conditions, include_input_factorial=include_input_factorial)
    return {
        "id": str(row["id"]),
        "group": str(row["group"]),
        "earlier": bool(audit["earlier"]),
        "second_revealed": bool(audit.get("second_revealed", False)),
        "natural_compatible": audit.get("natural") is not None,
        "pool": int(row.get("pool", 0)),
        "long": int(row.get("long", 0)),
        "length": width,
        "true_position": j,
        "decoy_position": decoy,
        "sham_position": int(sham_position),
        "sham_decoy_collision": bool(int(sham_position) == decoy),
        "row_sha256": token_sequence_sha256(row["x"]),
        "conditions": conditions,
        "controls": controls,
        "stats": stats,
    }
