"""Pure machinery for the causal one-letter mechanistic experiment."""

import json
import math
import random
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from typing import Any

import torch

from competition.initials.evaluation.jsonl import sha256_file

BRANCHES = ("clean", "true", "rival", "sham")
DONOR_BRANCHES = ("true", "rival")
CORE_TRANSPLANT_LAYERS = (13, 14, 15)
EARLY_TRANSPLANT_LAYERS = (0, 7)
ALL_TRANSPLANT_LAYERS = (0, 7, 13, 14, 15)
CONTROL_TOLERANCE = 0.001
BF16_PARITY_TOLERANCE = 0.05
FP32_PARITY_TOLERANCE = 0.0001
LETTERS = "abcdefghijklmnopqrstuvwxyz"
BOOTSTRAP_SEEDS = {
    "true_minus_sham": 42,
    "rival_minus_sham": 43,
    "block14": 44,
    "tail_minus_base": 45,
}
PRIMARY_CONDITIONS = (
    "clean",
    "true",
    "rival",
    "sham",
    "p13_true",
    "p13_rival",
    "p14_true",
    "p14_rival",
    "p15_true",
    "p15_rival",
)


class HookCallError(RuntimeError):
    """A decoder-input hook did not fire exactly once."""


class CausalDeadlineExceeded(RuntimeError):
    """The internal stop fired before a causal forward."""


def read_jsonl_lf(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL artifact by LF bytes only, never by Unicode line boundaries."""
    data = Path(path).read_bytes()
    rows = []
    for line_number, line in enumerate(data.split(b"\n"), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: each row must be an object")
        rows.append(value)
    return rows


def one_token_edit(sequence: list[int], position: int, replacement: int) -> list[int]:
    edited = list(sequence)
    if not 0 <= int(position) < len(edited):
        raise ValueError(f"edit position {position} is outside a sequence of length {len(edited)}")
    if int(edited[int(position)]) == int(replacement):
        raise ValueError("the one-token edit does not change the source token")
    edited[int(position)] = int(replacement)
    differences = [index for index, (left, right) in enumerate(zip(sequence, edited, strict=True)) if left != right]
    if differences != [int(position)]:
        raise ValueError(f"edit must change exactly one token, changed {differences}")
    return edited


def branch_sequence(row: dict[str, Any], branch: str) -> list[int]:
    sequence = [int(token) for token in row["x"]]
    if branch == "clean":
        return sequence
    if branch not in {"true", "rival", "sham"}:
        raise KeyError(branch)
    position, replacement = row[branch]
    return one_token_edit(sequence, int(position), int(replacement))


def validate_prepared_row(row: dict[str, Any], path: str | Path, line_number: int) -> dict[str, Any]:
    required = {"gold_id", "group", "id", "long", "pool", "prompt_hash_ok", "rival", "rival_id", "sham", "true", "x"}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"{path}:{line_number}: missing prepared-row keys {missing}")
    checked = dict(row)
    checked["x"] = [int(token) for token in row["x"]]
    if len(checked["x"]) < 3:
        raise ValueError(f"{path}:{line_number}: prepared sequence is too short")
    if not bool(checked["prompt_hash_ok"]):
        raise ValueError(f"{path}:{line_number}: prepared prompt hash check is false")
    for branch in ("true", "rival", "sham"):
        value = checked[branch]
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{path}:{line_number}: {branch} edit must be [position, token]")
        checked[branch] = [int(value[0]), int(value[1])]
    if checked["true"][0] != checked["rival"][0]:
        raise ValueError(f"{path}:{line_number}: true and rival edits must share one source position")
    if checked["true"][0] == checked["sham"][0]:
        raise ValueError(f"{path}:{line_number}: sham must edit a different source position")
    if checked["true"][1] == checked["rival"][1]:
        raise ValueError(f"{path}:{line_number}: true and rival replacement tokens must differ")
    if int(checked["gold_id"]) == int(checked["rival_id"]):
        raise ValueError(f"{path}:{line_number}: gold and rival token ids must differ")
    for branch in ("true", "rival", "sham"):
        position, replacement = checked[branch]
        if position >= len(checked["x"]) - 1:
            raise ValueError(f"{path}:{line_number}: {branch} edit does not precede the prediction position")
        one_token_edit(checked["x"], position, replacement)
    checked["gold_id"] = int(checked["gold_id"])
    checked["rival_id"] = int(checked["rival_id"])
    checked["pool"] = int(checked["pool"])
    checked["long"] = int(checked["long"])
    checked["source_position"] = int(checked["true"][0])
    checked["sham_position"] = int(checked["sham"][0])
    checked["prediction_position"] = len(checked["x"]) - 1
    return checked


def load_prepared_rows(path: str | Path, domain: str, expected_sha256: str) -> list[dict[str, Any]]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"prepared input hash mismatch for {path}: expected {expected_sha256}, got {actual}")
    rows = []
    for line_number, row in enumerate(read_jsonl_lf(path), 1):
        checked = validate_prepared_row(row, path, line_number)
        checked["domain"] = domain
        rows.append(checked)
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: row ids are not unique")
    return rows


def prepare_experiment_rows(chat_rows: list[dict[str, Any]], service_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(chat_rows) + list(service_rows)
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("row ids are not unique across chat and service inputs")
    for index, row in enumerate(rows):
        row["row_index"] = index
    return rows


def prediction_position(prompt_length: int, token_index: int) -> int:
    """Position that predicts the first token at zero-based completion token_index."""
    position = int(prompt_length) + int(token_index) - 1
    if position < 0:
        raise ValueError("prediction position cannot be negative")
    return position


def text_config_of(config: Any) -> Any:
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(config, "text_config", config)


def model_text_config(model: Any) -> Any:
    return text_config_of(model.config)


def find_text_model(model: Any) -> Any:
    candidates = [model]
    modules = getattr(model, "modules", None)
    if callable(modules):
        candidates.extend(list(modules()))
    for module in candidates:
        layers = getattr(module, "layers", None)
        if layers is not None and hasattr(module, "norm") and hasattr(module, "embed_tokens"):
            return module
    raise ValueError("could not find the text model with decoder layers, embedding and final norm")


def find_lm_head(model: Any) -> Any:
    if hasattr(model, "lm_head"):
        return model.lm_head
    modules = getattr(model, "modules", None)
    if callable(modules):
        for module in modules():
            if hasattr(module, "lm_head"):
                return module.lm_head
    raise ValueError("could not find lm_head")


def readout_modules(model: Any) -> tuple[Any, Any]:
    text_model = find_text_model(model)
    return text_model.norm, find_lm_head(model)


def exact_softcap_readout(hidden: torch.Tensor, norm: Any, lm_head: Any, softcap: float) -> torch.Tensor:
    """Apply the final norm once, then the tied head and configured softcap."""
    with torch.inference_mode():
        logits = lm_head(norm(hidden))
        logits = logits / softcap
        logits = torch.tanh(logits)
        return logits * softcap


def full_shape_softcap_readout(
    hidden: torch.Tensor,
    positions: list[int],
    norm: Any,
    lm_head: Any,
    softcap: float,
) -> torch.Tensor:
    """Project the full sequence once, then select the prediction rows."""
    if hidden.ndim != 3 or hidden.shape[0] != len(positions):
        raise ValueError("full-shape readout requires batch, time and feature dimensions")
    logits = exact_softcap_readout(hidden, norm, lm_head, softcap)
    return select_prediction_logits(logits, positions)


def sliced_softcap_readout(
    hidden: torch.Tensor,
    positions: list[int],
    norm: Any,
    lm_head: Any,
    softcap: float,
) -> torch.Tensor:
    """Select hidden rows before projection for comparison with the native shape."""
    if hidden.ndim != 3 or hidden.shape[0] != len(positions):
        raise ValueError("sliced readout requires batch, time and feature dimensions")
    batch_indices = torch.arange(len(positions), device=hidden.device)
    position_indices = torch.tensor(positions, device=hidden.device, dtype=torch.long)
    sliced = hidden[batch_indices, position_indices]
    return exact_softcap_readout(sliced, norm, lm_head, softcap)


def readout_shape_difference(
    hidden: torch.Tensor,
    positions: list[int],
    norm: Any,
    lm_head: Any,
    softcap: float,
) -> float:
    full = full_shape_softcap_readout(hidden, positions, norm, lm_head, softcap)
    sliced = sliced_softcap_readout(hidden, positions, norm, lm_head, softcap)
    return float((full.float() - sliced.float()).abs().max().detach().cpu().item())


def left_pad_batch(
    sequences: list[list[int]],
    pad_token_id: int,
    device: torch.device,
    width: int | None = None,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("cannot pad an empty batch or empty sequence")
    measured_width = max(len(sequence) for sequence in sequences)
    if width is None:
        width = measured_width
    if width < measured_width:
        raise ValueError(f"batch width {width} is shorter than longest sequence {measured_width}")
    input_ids = torch.full((len(sequences), width), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    position_ids = torch.zeros((len(sequences), width), dtype=torch.long)
    pads = []
    for row, sequence in enumerate(sequences):
        pad = width - len(sequence)
        pads.append(pad)
        input_ids[row, pad:] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, pad:] = 1
        position_ids[row, pad:] = torch.arange(len(sequence), dtype=torch.long)
    return (
        {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "position_ids": position_ids.to(device),
        },
        pads,
    )


def edited_source_positions(rows: list[dict[str, Any]], pads: list[int]) -> list[int]:
    return [int(pad) + int(row["source_position"]) for row, pad in zip(rows, pads, strict=True)]


def prediction_positions(rows: list[dict[str, Any]], pads: list[int]) -> list[int]:
    return [int(pad) + int(row["prediction_position"]) for row, pad in zip(rows, pads, strict=True)]


def sham_positions(rows: list[dict[str, Any]], pads: list[int]) -> list[int]:
    return [int(pad) + int(row["sham_position"]) for row, pad in zip(rows, pads, strict=True)]


def make_length_sorted_batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ordered = sorted(rows, key=lambda row: (len(row["x"]), str(row["id"])))
    return [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]


class ResidualTokenHook:
    """Capture or replace one residual vector at the input of one decoder block."""

    def __init__(self, positions: list[int], donors: Any = None, capture: bool = False):
        self.positions = [int(position) for position in positions]
        self.donors = donors
        self.capture = capture
        self.calls = 0
        self.captured: list[torch.Tensor] = []

    def donor_vector(self, batch_index: int) -> torch.Tensor:
        if isinstance(self.donors, torch.Tensor):
            return self.donors[batch_index]
        return self.donors[batch_index]

    def __call__(self, module: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        del module
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError("decoder-input hook fired more than once in one forward")
        if not isinstance(args, tuple) or not args:
            raise RuntimeError("decoder block forward did not receive positional hidden states")
        hidden = args[0]
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError("decoder block input must have batch, time and feature dimensions")
        if hidden.shape[0] != len(self.positions):
            raise ValueError(
                f"hook batch mismatch: hidden batch {hidden.shape[0]}, positions {len(self.positions)}"
            )
        width = int(hidden.shape[1])
        for batch_index, position in enumerate(self.positions):
            if not 0 <= position < width - 1:
                raise ValueError(
                    f"hook source position {position} in row {batch_index} does not precede the width-{width} prediction"
                )
            if self.capture:
                self.captured.append(hidden[batch_index, position].detach().clone())
        if self.donors is None:
            return None
        donor_count = int(self.donors.shape[0]) if isinstance(self.donors, torch.Tensor) else len(self.donors)
        if donor_count != len(self.positions):
            raise ValueError(f"donor batch mismatch: {donor_count} donors for {len(self.positions)} rows")
        replacement = hidden.clone()
        for batch_index, position in enumerate(self.positions):
            donor = self.donor_vector(batch_index).to(device=hidden.device, dtype=hidden.dtype)
            if donor.shape != replacement[batch_index, position].shape:
                raise ValueError(f"donor shape {tuple(donor.shape)} does not match residual shape")
            replacement[batch_index, position] = donor
        return (replacement,) + args[1:]


class PositionOutputCapture:
    """Capture one position from a decoder block's output, before the final norm."""

    def __init__(self, positions: list[int]):
        self.positions = [int(position) for position in positions]
        self.calls = 0
        self.captured: torch.Tensor | None = None

    def __call__(self, module: Any, args: tuple[Any, ...], output: Any) -> None:
        del module, args
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError("decoder-output capture fired more than once in one forward")
        tensor = output if isinstance(output, torch.Tensor) else output[0]
        if tensor.ndim != 3 or tensor.shape[0] != len(self.positions):
            raise ValueError("decoder block output has an unexpected shape")
        width = int(tensor.shape[1])
        if any(position < 0 or position >= width for position in self.positions):
            raise ValueError(f"capture positions {self.positions} exceed sequence width {width}")
        batch_indices = torch.arange(len(self.positions), device=tensor.device)
        position_indices = torch.tensor(self.positions, device=tensor.device, dtype=torch.long)
        self.captured = tensor[batch_indices, position_indices].detach().clone()


class FullSequenceCapture:
    """Capture a decoder block's complete output before the final norm."""

    def __init__(self):
        self.calls = 0
        self.captured: torch.Tensor | None = None

    def __call__(self, module: Any, args: tuple[Any, ...], output: Any) -> None:
        del module, args
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError("full-sequence capture fired more than once in one forward")
        tensor = output if isinstance(output, torch.Tensor) else output[0]
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
            raise ValueError("decoder block full output has an unexpected shape")
        self.captured = tensor.detach().clone()


@contextmanager
def full_sequence_capture_context(text_model: Any, layer: int):
    record = FullSequenceCapture()
    handle = text_model.layers[int(layer)].register_forward_hook(record)
    try:
        yield record
    finally:
        handle.remove()


@contextmanager
def residual_hook_context(
    text_model: Any,
    layers: list[int] | tuple[int, ...],
    positions: list[int],
    donors_by_layer: dict[int, Any] | None = None,
    capture: bool = False,
):
    records = {}
    handles = []
    try:
        for layer in layers:
            donors = None if donors_by_layer is None else donors_by_layer.get(int(layer))
            record = ResidualTokenHook(positions, donors=donors, capture=capture)
            handle = text_model.layers[int(layer)].register_forward_pre_hook(record)
            records[int(layer)] = record
            handles.append(handle)
        yield records
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def output_capture_context(text_model: Any, layers: list[int] | tuple[int, ...], positions: list[int]):
    records = {}
    handles = []
    try:
        for layer in layers:
            record = PositionOutputCapture(positions)
            handle = text_model.layers[int(layer)].register_forward_hook(record)
            records[int(layer)] = record
            handles.append(handle)
        yield records
    finally:
        for handle in handles:
            handle.remove()


def require_one_hook_call(records: dict[int, Any], label: str) -> None:
    bad = {layer: record.calls for layer, record in records.items() if int(record.calls) != 1}
    if bad:
        raise HookCallError(f"{label}: decoder hooks must fire exactly once, got {bad}")


def causal_forward(
    model: Any,
    encoded: dict[str, torch.Tensor],
    output_attentions: bool = False,
) -> Any:
    if getattr(model, "training", False):
        raise RuntimeError("mechanistic probe forwards require eval mode")
    kwargs: dict[str, Any] = {
        **encoded,
        "use_cache": False,
        "logits_to_keep": 0,
        "output_hidden_states": False,
    }
    if output_attentions:
        kwargs["output_attentions"] = True
    with torch.inference_mode():
        return model(**kwargs)


def select_prediction_logits(logits: torch.Tensor, positions: list[int]) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[0] != len(positions):
        raise ValueError("native logits must have batch, time and vocabulary dimensions")
    batch_indices = torch.arange(len(positions), device=logits.device)
    position_indices = torch.tensor(positions, device=logits.device, dtype=torch.long)
    return logits[batch_indices, position_indices]


def margin_and_pair(logits: torch.Tensor, rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gold_ids = torch.tensor([int(row["gold_id"]) for row in rows], device=logits.device, dtype=torch.long)
    rival_ids = torch.tensor([int(row["rival_id"]) for row in rows], device=logits.device, dtype=torch.long)
    gold = logits.gather(1, gold_ids[:, None]).squeeze(1)
    rival = logits.gather(1, rival_ids[:, None]).squeeze(1)
    return gold - rival, gold, rival


def run_single_forward(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    branch: str,
    pad_token_id: int,
    device: torch.device,
    width: int,
    capture_layers: tuple[int, ...] = (),
    patch_layer: int | None = None,
    patch_donors: Any = None,
    capture_output_layer: int | None = None,
    output_attentions: bool = False,
) -> dict[str, Any]:
    sequences = [branch_sequence(row, branch) for row in rows]
    encoded, pads = left_pad_batch(sequences, pad_token_id, device, width=width)
    positions = edited_source_positions(rows, pads)
    pred_positions = prediction_positions(rows, pads)
    residual_layers = tuple(capture_layers) if patch_layer is None else (int(patch_layer),)
    donors_by_layer = None if patch_layer is None else {int(patch_layer): patch_donors}
    capture = patch_layer is None and bool(capture_layers)
    capture_context = (
        full_sequence_capture_context(text_model, int(capture_output_layer))
        if capture_output_layer is not None
        else nullcontext(None)
    )
    with residual_hook_context(
        text_model,
        residual_layers,
        positions,
        donors_by_layer=donors_by_layer,
        capture=capture,
    ) as residual_records, capture_context as full_record:
        output = causal_forward(model, encoded, output_attentions=output_attentions)
    if residual_layers:
        require_one_hook_call(residual_records, "residual probe")
    prediction_logits = select_prediction_logits(output.logits, pred_positions)
    margins, gold, rival = margin_and_pair(prediction_logits, rows)
    captures = {}
    if capture:
        for layer, record in residual_records.items():
            if len(record.captured) != len(rows):
                raise HookCallError(f"capture at block {layer} has {len(record.captured)} rows for batch {len(rows)}")
            captures[layer] = torch.stack(record.captured)
    final_hidden = None
    final_hidden_full = None
    if capture_output_layer is not None:
        if full_record.calls != 1 or full_record.captured is None:
            raise HookCallError("full-sequence output capture must fire exactly once")
        final_hidden_full = full_record.captured
        batch_indices = torch.arange(len(pred_positions), device=final_hidden_full.device)
        position_indices = torch.tensor(pred_positions, device=final_hidden_full.device, dtype=torch.long)
        final_hidden = final_hidden_full[batch_indices, position_indices].detach().clone()
    del output
    return {
        "logits": prediction_logits,
        "margins": margins,
        "gold_logits": gold,
        "rival_logits": rival,
        "captures": captures,
        "final_hidden": final_hidden,
        "final_hidden_full": final_hidden_full,
        "pads": pads,
        "source_positions": positions,
        "prediction_positions": pred_positions,
    }


def compare_margin_outputs(reference: dict[str, Any], treatment: dict[str, Any]) -> dict[str, float]:
    logit_diff = (reference["logits"].float() - treatment["logits"].float()).abs().max()
    margin_diff = (reference["margins"].float() - treatment["margins"].float()).abs().max()
    return {
        "max_abs_logit_diff": float(logit_diff.detach().cpu().item()),
        "max_abs_margin_diff": float(margin_diff.detach().cpu().item()),
    }


def run_causal_batch(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
    norm: Any,
    lm_head: Any,
    softcap: float,
    capture_layers: tuple[int, ...] = ALL_TRANSPLANT_LAYERS,
    transplant_layers: tuple[int, ...] = CORE_TRANSPLANT_LAYERS,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    def checked_single_forward(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if callable(deadline_exceeded) and bool(deadline_exceeded()):
            raise CausalDeadlineExceeded("internal time budget reached before a causal forward")
        return run_single_forward(*args, **kwargs)

    width = max(len(row["x"]) for row in rows)
    final_layer = len(text_model.layers) - 1
    outputs: dict[str, dict[str, Any]] = {}
    outputs["clean"] = checked_single_forward(
        model,
        text_model,
        rows,
        "clean",
        pad_token_id,
        device,
        width,
        capture_layers=(14,),
        capture_output_layer=final_layer,
    )
    outputs["repeat"] = checked_single_forward(model, text_model, rows, "clean", pad_token_id, device, width)
    for branch in DONOR_BRANCHES:
        outputs[branch] = checked_single_forward(
            model,
            text_model,
            rows,
            branch,
            pad_token_id,
            device,
            width,
            capture_layers=capture_layers,
        )
    outputs["sham"] = checked_single_forward(model, text_model, rows, "sham", pad_token_id, device, width)

    for layer in transplant_layers:
        for donor_branch in DONOR_BRANCHES:
            key = f"p{layer}_{donor_branch}"
            outputs[key] = checked_single_forward(
                model,
                text_model,
                rows,
                "clean",
                pad_token_id,
                device,
                width,
                patch_layer=layer,
                patch_donors=outputs[donor_branch]["captures"][layer],
            )
    outputs["identity"] = checked_single_forward(
        model,
        text_model,
        rows,
        "clean",
        pad_token_id,
        device,
        width,
        patch_layer=14,
        patch_donors=outputs["clean"]["captures"][14],
    )

    controls = {
        "repeat": compare_margin_outputs(outputs["clean"], outputs["repeat"]),
        "identity": compare_margin_outputs(outputs["clean"], outputs["identity"]),
    }
    if 15 in transplant_layers:
        controls["block15_true_null"] = compare_margin_outputs(outputs["clean"], outputs["p15_true"])
        controls["block15_rival_null"] = compare_margin_outputs(outputs["clean"], outputs["p15_rival"])
    worst_control_logit = max((value["max_abs_logit_diff"] for value in controls.values()), default=0.0)
    worst_control_margin = max((value["max_abs_margin_diff"] for value in controls.values()), default=0.0)

    full_hidden = outputs["clean"].pop("final_hidden_full")
    if full_hidden is None:
        raise HookCallError("clean forward did not capture the final block output")
    manual_logits = full_shape_softcap_readout(
        full_hidden,
        outputs["clean"]["prediction_positions"],
        norm,
        lm_head,
        float(softcap),
    )
    sliced_logits = sliced_softcap_readout(
        full_hidden,
        outputs["clean"]["prediction_positions"],
        norm,
        lm_head,
        float(softcap),
    )
    parity_diff = float((manual_logits.float() - outputs["clean"]["logits"].float()).abs().max().detach().cpu().item())
    shape_diff = float((manual_logits.float() - sliced_logits.float()).abs().max().detach().cpu().item())
    del full_hidden, manual_logits, sliced_logits
    return {
        "outputs": outputs,
        "controls": controls,
        "validity": {
            "tolerance": CONTROL_TOLERANCE,
            "max_abs_logit_diff": worst_control_logit,
            "max_abs_margin_diff": worst_control_margin,
            "passed": worst_control_logit <= CONTROL_TOLERANCE and worst_control_margin <= CONTROL_TOLERANCE,
        },
        "readout_parity": {
            "final_layer": final_layer,
            "max_abs_logit_diff": parity_diff,
            "sliced_vs_full_max_abs_logit_diff": shape_diff,
            "tolerance_bf16": BF16_PARITY_TOLERANCE,
            "passed": parity_diff <= BF16_PARITY_TOLERANCE,
        },
    }


@contextmanager
def adapter_context(model: Any, adapter: str):
    if adapter == "base":
        disable = getattr(model, "disable_adapter", None)
        if callable(disable):
            with disable():
                yield
        else:
            yield
        return
    set_adapter = getattr(model, "set_adapter", None)
    if not callable(set_adapter):
        raise ValueError("model does not support adapter switching")
    set_adapter(adapter)
    yield


def audit_left_padding(
    model: Any,
    rows: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot audit padding without rows")
    shortest = min(rows, key=lambda row: (len(row["x"]), str(row["id"])))
    longest = max(rows, key=lambda row: (len(row["x"]), str(row["id"])))
    pair = [longest, shortest]
    sequences = [list(row["x"]) for row in pair]
    width = max(len(sequence) for sequence in sequences)
    encoded, pads = left_pad_batch(sequences, pad_token_id, device, width=width)
    output = causal_forward(model, encoded)
    positions = prediction_positions(pair, pads)
    padded_logits = select_prediction_logits(output.logits, positions)
    del output
    diffs = []
    for index, row in enumerate(pair):
        single_encoded, single_pads = left_pad_batch([list(row["x"])], pad_token_id, device)
        single_output = causal_forward(model, single_encoded)
        single_positions = prediction_positions([row], single_pads)
        single_logits = select_prediction_logits(single_output.logits, single_positions)[0]
        del single_output
        diffs.append(float((single_logits.float() - padded_logits[index].float()).abs().max().detach().cpu().item()))
    return {
        "row_ids": [str(row["id"]) for row in pair],
        "lengths": [len(row["x"]) for row in pair],
        "max_abs_logit_diff": max(diffs),
        "row_max_abs_logit_diff": diffs,
        "tolerance_bf16": BF16_PARITY_TOLERANCE,
        "passed": max(diffs) <= BF16_PARITY_TOLERANCE,
        "example_forwards": 4,
    }


def _append_condition_rows(
    records: dict[int, dict[str, Any]],
    batch_rows: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
) -> None:
    for key, output in outputs.items():
        if key in {"repeat", "identity"}:
            continue
        margins = output["margins"].detach().cpu().tolist()
        gold_logits = output["gold_logits"].detach().cpu().tolist()
        rival_logits = output["rival_logits"].detach().cpu().tolist()
        for local_index, row in enumerate(batch_rows):
            record = records[int(row["row_index"])]
            record["margins"][key] = float(margins[local_index])
            record["logit_pairs"][key] = [float(gold_logits[local_index]), float(rival_logits[local_index])]


def _merge_batch_validity(aggregate: dict[str, Any], batch: dict[str, Any]) -> None:
    for name, values in batch["controls"].items():
        current = aggregate["controls"].setdefault(
            name,
            {"max_abs_logit_diff": 0.0, "max_abs_margin_diff": 0.0, "passed": True},
        )
        current["max_abs_logit_diff"] = max(float(current["max_abs_logit_diff"]), float(values["max_abs_logit_diff"]))
        current["max_abs_margin_diff"] = max(float(current["max_abs_margin_diff"]), float(values["max_abs_margin_diff"]))
        current["passed"] = bool(current["passed"]) and values["max_abs_logit_diff"] <= CONTROL_TOLERANCE and values[
            "max_abs_margin_diff"
        ] <= CONTROL_TOLERANCE
    parity = batch["readout_parity"]
    aggregate["readout_parity"]["max_abs_logit_diff"] = max(
        float(aggregate["readout_parity"]["max_abs_logit_diff"]), float(parity["max_abs_logit_diff"])
    )
    aggregate["readout_parity"]["passed"] = bool(aggregate["readout_parity"]["passed"]) and bool(parity["passed"])
    aggregate["localization_valid"] = all(bool(value["passed"]) for value in aggregate["controls"].values())


def run_causal_adapter(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    adapter: str,
    pad_token_id: int,
    device: torch.device,
    norm: Any,
    lm_head: Any,
    softcap: float,
    batch_size: int,
    capture_layers: tuple[int, ...] = ALL_TRANSPLANT_LAYERS,
    transplant_layers: tuple[int, ...] = CORE_TRANSPLANT_LAYERS,
    deadline_exceeded: Any = None,
    store_donors: bool = True,
    forward_deadline_exceeded: Any = None,
) -> dict[str, Any]:
    adapter_started = time.monotonic()
    batches = make_length_sorted_batches(rows, batch_size)
    records = {
        int(row["row_index"]): {
            "row_index": int(row["row_index"]),
            "id": str(row["id"]),
            "group": str(row["group"]),
            "domain": str(row["domain"]),
            "pool": int(row["pool"]),
            "long": int(row["long"]),
            "length": len(row["x"]),
            "source_position": int(row["source_position"]),
            "prediction_position": int(row["prediction_position"]),
            "gold_id": int(row["gold_id"]),
            "rival_id": int(row["rival_id"]),
            "margins": {},
            "logit_pairs": {},
        }
        for row in rows
    }
    aggregate = {
        "adapter": adapter,
        "controls": {},
        "readout_parity": {"max_abs_logit_diff": 0.0, "passed": True, "tolerance_bf16": BF16_PARITY_TOLERANCE},
        "localization_valid": True,
        "example_forwards": 0,
        "batch_forwards": 0,
        "padding_audit": None,
        "batch_size_requested": batch_size,
        "batch_size_used": batch_size,
        "padding_fallback": False,
        "incomplete": False,
        "incomplete_reason": "",
    }
    donor_store: dict[tuple[int, str], torch.Tensor] = {}
    with adapter_context(model, adapter):
        if batch_size == 1:
            padding_audit = {
                "row_ids": [],
                "lengths": [],
                "max_abs_logit_diff": 0.0,
                "row_max_abs_logit_diff": [],
                "tolerance_bf16": BF16_PARITY_TOLERANCE,
                "passed": True,
                "example_forwards": 0,
                "skipped": "batch size one has no padding",
            }
        else:
            padding_audit = audit_left_padding(model, rows, pad_token_id, device)
        aggregate["padding_audit"] = padding_audit
        aggregate["example_forwards"] += int(padding_audit["example_forwards"])
        aggregate["batch_forwards"] += 0 if batch_size == 1 else 3
        effective_batch_size = batch_size
        if not padding_audit["passed"]:
            effective_batch_size = 1
            batches = make_length_sorted_batches(rows, effective_batch_size)
            aggregate["batch_size_used"] = 1
            aggregate["padding_fallback"] = True
        for batch_rows in batches:
            if callable(deadline_exceeded) and bool(deadline_exceeded()):
                aggregate["incomplete"] = True
                aggregate["incomplete_reason"] = "internal time budget reached before the next causal batch"
                break
            result = run_causal_batch(
                model,
                text_model,
                batch_rows,
                pad_token_id,
                device,
                norm,
                lm_head,
                softcap,
                capture_layers=capture_layers,
                transplant_layers=transplant_layers,
                deadline_exceeded=forward_deadline_exceeded,
            )
            outputs = result["outputs"]
            _append_condition_rows(records, batch_rows, outputs)
            _merge_batch_validity(aggregate, result)
            forward_conditions = len(outputs)
            aggregate["batch_forwards"] += forward_conditions
            aggregate["example_forwards"] += forward_conditions * len(batch_rows)
            if store_donors:
                for donor_branch in DONOR_BRANCHES:
                    for layer, captured in outputs[donor_branch]["captures"].items():
                        key = (int(layer), donor_branch)
                        if key not in donor_store:
                            donor_store[key] = torch.empty(
                                (len(rows), captured.shape[1]),
                                dtype=captured.dtype,
                                device=torch.device("cpu"),
                            )
                        for local_index, row in enumerate(batch_rows):
                            donor_store[key][int(row["row_index"])] = captured[local_index].detach().cpu()
            del result, outputs
    ordered_records = [records[index] for index in sorted(records)]
    aggregate["records"] = ordered_records
    aggregate["donors"] = donor_store
    aggregate["batches"] = batches
    aggregate["wall_seconds"] = time.monotonic() - adapter_started
    return aggregate


def run_transplant_supplement(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    adapter_result: dict[str, Any],
    adapter: str,
    pad_token_id: int,
    device: torch.device,
    layers: tuple[int, ...] = EARLY_TRANSPLANT_LAYERS,
    deadline_exceeded: Any = None,
) -> dict[str, Any]:
    supplement_started = time.monotonic()
    donors = adapter_result["donors"]
    batches = adapter_result["batches"]
    records_by_index = {int(row["row_index"]): row for row in adapter_result["records"]}
    example_forwards = 0
    batch_forwards = 0
    incomplete = False
    with adapter_context(model, adapter):
        for batch_rows in batches:
            if callable(deadline_exceeded) and bool(deadline_exceeded()):
                incomplete = True
                break
            width = max(len(row["x"]) for row in batch_rows)
            for layer in layers:
                for donor_branch in DONOR_BRANCHES:
                    key = (int(layer), donor_branch)
                    if key not in donors:
                        raise ValueError(f"missing captured donor residuals for block {layer} {donor_branch}")
                    donor_batch = torch.stack(
                        [donors[key][int(row["row_index"])] for row in batch_rows]
                    ).to(device)
                    output = run_single_forward(
                        model,
                        text_model,
                        batch_rows,
                        "clean",
                        pad_token_id,
                        device,
                        width,
                        patch_layer=layer,
                        patch_donors=donor_batch,
                    )
                    margin_key = f"p{layer}_{donor_branch}"
                    margins = output["margins"].detach().cpu().tolist()
                    gold_logits = output["gold_logits"].detach().cpu().tolist()
                    rival_logits = output["rival_logits"].detach().cpu().tolist()
                    for local_index, row in enumerate(batch_rows):
                        record = records_by_index[int(row["row_index"])]
                        record["margins"][margin_key] = float(margins[local_index])
                        record["logit_pairs"][margin_key] = [
                            float(gold_logits[local_index]),
                            float(rival_logits[local_index]),
                        ]
                    example_forwards += len(batch_rows)
                    batch_forwards += 1
                    del output
    return {
        "example_forwards": example_forwards,
        "batch_forwards": batch_forwards,
        "layers": list(layers),
        "incomplete": incomplete,
        "wall_seconds": time.monotonic() - supplement_started,
    }


def clustered_interval(
    values: list[float],
    groups: list[str],
    statistic: str = "median",
    resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    if len(values) != len(groups):
        raise ValueError("values and groups must have the same length")
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    by_group: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        by_group[str(group)].append(float(value))
    clustered = list(by_group.values())

    def apply_statistic(sample: list[float]) -> float:
        if statistic == "median":
            return float(median(sample))
        if statistic == "mean":
            return float(sum(sample) / len(sample))
        raise ValueError(f"unknown bootstrap statistic {statistic}")

    point = apply_statistic([float(value) for value in values])
    rng = random.Random(seed)
    bootstraps = []
    for _ in range(int(resamples)):
        chosen = [clustered[rng.randrange(len(clustered))] for _ in range(len(clustered))]
        flattened = [value for cluster in chosen for value in cluster]
        bootstraps.append(apply_statistic(flattened))
    bootstraps.sort()

    def percentile(probability: float) -> float:
        index = min(len(bootstraps) - 1, max(0, int(math.floor(probability * (len(bootstraps) - 1)))))
        return float(bootstraps[index])

    return {
        "statistic": statistic,
        "point": point,
        "lower95": percentile(0.025),
        "upper95": percentile(0.975),
        "resamples": int(resamples),
        "clusters": len(clustered),
        "rows": len(values),
        "seed": int(seed),
    }


def finite_margins(records: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in records:
        value = row["margins"].get(key)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return values


def row_deltas(records: list[dict[str, Any]], left: str, right: str) -> tuple[list[float], list[str]]:
    values = []
    groups = []
    for row in records:
        if left in row["margins"] and right in row["margins"]:
            values.append(float(row["margins"][left]) - float(row["margins"][right]))
            groups.append(str(row["group"]))
    return values, groups


def validate_complete_paired_records(
    causal_by_adapter: dict[str, list[dict[str, Any]]],
    required_conditions: tuple[str, ...] = PRIMARY_CONDITIONS,
) -> None:
    """Admit only unique, fully paired primary records with finite outputs."""
    if not causal_by_adapter:
        raise ValueError("no causal records were produced")
    reference_ids = None
    reference_adapter = ""
    for adapter, records in sorted(causal_by_adapter.items()):
        if not records:
            raise ValueError(f"{adapter}: no causal records were produced")
        ids = [str(row["id"]) for row in records]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{adapter}: causal row ids are not unique")
        if reference_ids is None:
            reference_ids = set(ids)
            reference_adapter = adapter
        elif set(ids) != reference_ids:
            raise ValueError(f"{adapter}: causal row ids are not paired with {reference_adapter}")
        for row in records:
            missing = [condition for condition in required_conditions if condition not in row["margins"]]
            if missing:
                raise ValueError(f"{adapter}:{row['id']}: missing required margins {missing}")
            for condition in required_conditions:
                margin = float(row["margins"][condition])
                pair = row["logit_pairs"].get(condition)
                pair_finite = isinstance(pair, list) and len(pair) == 2 and all(math.isfinite(float(value)) for value in pair)
                if not math.isfinite(margin) or not pair_finite:
                    raise ValueError(f"{adapter}:{row['id']}:{condition}: causal outputs are not finite")


def preregistered_rules(
    causal_by_adapter: dict[str, list[dict[str, Any]]],
    resamples: int = 10000,
    seeds: dict[str, int] | None = None,
) -> dict[str, Any]:
    bootstrap_seeds = dict(BOOTSTRAP_SEEDS if seeds is None else seeds)
    if sorted(bootstrap_seeds) != sorted(BOOTSTRAP_SEEDS):
        raise ValueError(f"bootstrap seeds must have keys {sorted(BOOTSTRAP_SEEDS)}")
    per_adapter = {}
    for adapter, records in causal_by_adapter.items():
        hint_values, hint_groups = row_deltas(records, "true", "sham")
        rival_values, rival_groups = row_deltas(records, "rival", "sham")
        patch_values, patch_groups = row_deltas(records, "p14_true", "p14_rival")
        hint = clustered_interval(
            hint_values, hint_groups, "median", resamples, int(bootstrap_seeds["true_minus_sham"])
        )
        rival = clustered_interval(
            rival_values, rival_groups, "median", resamples, int(bootstrap_seeds["rival_minus_sham"])
        )
        patch = clustered_interval(
            patch_values, patch_groups, "median", resamples, int(bootstrap_seeds["block14"])
        )
        strong = bool(hint["point"] > 1.0 and hint["lower95"] > 0.0 and rival["upper95"] < 0.0)
        weak = bool(hint["upper95"] <= 1.0 or rival["lower95"] >= 0.0)
        classification = "strong" if strong else ("weak" if weak else "inconclusive")
        per_adapter[adapter] = {
            "hint_true_minus_sham": {
                **hint,
                "threshold_nats": 1.0,
                "median_above_1_nat": bool(hint["point"] > 1.0),
                "positive_lower_bound": bool(hint["lower95"] > 0.0),
                "upper_bound_at_or_below_1_nat": bool(hint["upper95"] <= 1.0),
            },
            "rival_minus_sham": {
                **rival,
                "negative_upper_bound": bool(rival["upper95"] < 0.0),
                "lower_bound_at_or_above_zero": bool(rival["lower95"] >= 0.0),
            },
            "block14_true_minus_rival_transplant": {
                **patch,
                "positive_lower_bound": bool(patch["lower95"] > 0.0),
            },
            "strong_steering": strong,
            "weak_steering": weak,
            "inconclusive_steering": bool(not strong and not weak),
            "steering_classification": classification,
            "causal_one_letter_fires": strong,
            "block14_route_fires": bool(patch["lower95"] > 0.0),
        }
    treatment = None
    if "base" in causal_by_adapter and "tail" in causal_by_adapter:
        base_rows = {str(row["id"]): row for row in causal_by_adapter["base"]}
        tail_rows = {str(row["id"]): row for row in causal_by_adapter["tail"]}
        values = []
        groups = []
        for row_id, tail in sorted(tail_rows.items()):
            base = base_rows[row_id]
            tail_effect = float(tail["margins"]["true"]) - float(tail["margins"]["sham"])
            base_effect = float(base["margins"]["true"]) - float(base["margins"]["sham"])
            values.append(tail_effect - base_effect)
            groups.append(str(tail["group"]))
        interval = clustered_interval(
            values, groups, "median", resamples, int(bootstrap_seeds["tail_minus_base"])
        )
        mean_interval = clustered_interval(
            values, groups, "mean", resamples, int(bootstrap_seeds["tail_minus_base"])
        )
        treatment = {
            "paired_statistic": "median of within-row tail true-sham effect minus base true-sham effect",
            "median": interval,
            "mean": {**mean_interval, "diagnostic_not_preregistered": True},
            "positive_median_effect": bool(interval["point"] > 0.0),
            "positive_lower_bound": bool(interval["lower95"] > 0.0),
            "clears_zero": bool(interval["lower95"] > 0.0),
            "fires": bool(interval["lower95"] > 0.0),
        }
    return {"per_adapter": per_adapter, "tail_minus_base_treatment": treatment}


def primary_routing_decision(
    rules: dict[str, Any],
    validity: dict[str, dict[str, Any]],
    primary_adapters: tuple[str, ...] = ("base", "tail"),
) -> dict[str, Any]:
    """Combine the registered steering definitions with the validity gate."""
    missing = [adapter for adapter in primary_adapters if adapter not in rules["per_adapter"] or adapter not in validity]
    checks_passed = not missing and all(
        bool(validity[adapter].get("probe_checks_passed")) for adapter in primary_adapters
    )
    tail = rules["per_adapter"].get("tail", {})
    statistical = str(tail.get("statistical_steering_classification", tail.get("steering_classification", "inconclusive")))
    classification = "invalid" if not checks_passed else statistical
    strong = bool(checks_passed and classification == "strong")
    weak = bool(checks_passed and classification == "weak")
    inconclusive = bool(checks_passed and classification == "inconclusive")
    route = bool(checks_passed and tail.get("block14_route_fires"))
    if not checks_passed:
        probe_result = "invalid"
    elif weak:
        probe_result = "weak"
    elif strong and route:
        probe_result = "strong_with_block14_route"
    elif strong:
        probe_result = "strong_without_clear_route"
    else:
        probe_result = "inconclusive"
    treatment = rules.get("tail_minus_base_treatment") or {}
    return {
        "primary_adapters": list(primary_adapters),
        "missing_primary_adapters": missing,
        "all_primary_adapter_checks_passed": checks_passed,
        "statistical_tail_classification_before_validity": statistical,
        "steering_classification": classification,
        "strong_steering": strong,
        "weak_steering": weak,
        "inconclusive": inconclusive,
        "invalid": not checks_passed,
        "block14_route": route,
        "route_boolean": route,
        "probe_result": probe_result,
        "enhanced_steering_post_training": bool(checks_passed and treatment.get("clears_zero")),
    }


def flip_strata(causal_by_adapter: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    condition_names = sorted(
        {
            condition
            for records in causal_by_adapter.values()
            for row in records
            for condition in row["margins"]
            if condition != "clean"
        }
    )
    for adapter, records in sorted(causal_by_adapter.items()):
        for condition in condition_names:
            grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
            for row in records:
                if condition in row["margins"] and "clean" in row["margins"]:
                    grouped[(str(row["domain"]), int(row["pool"]))].append(row)
            for (domain, pool), values in sorted(grouped.items()):
                sign_changes = 0
                to_gold = 0
                to_rival = 0
                for row in values:
                    clean = float(row["margins"]["clean"])
                    treated = float(row["margins"][condition])
                    clean_sign = 1 if clean > 0 else (-1 if clean < 0 else 0)
                    treated_sign = 1 if treated > 0 else (-1 if treated < 0 else 0)
                    if clean_sign != treated_sign:
                        sign_changes += 1
                    if clean <= 0 < treated:
                        to_gold += 1
                    if clean >= 0 > treated:
                        to_rival += 1
                rows.append(
                    {
                        "adapter": adapter,
                        "condition": condition,
                        "domain": domain,
                        "pool": pool,
                        "stratum": "present" if pool else "absent",
                        "rows": len(values),
                        "sign_changes": sign_changes,
                        "sign_change_rate": sign_changes / len(values),
                        "flips_to_gold": to_gold,
                        "flip_to_gold_rate": to_gold / len(values),
                        "flips_to_rival": to_rival,
                        "flip_to_rival_rate": to_rival / len(values),
                    }
                )
    return rows


def build_letter_masks(tokenizer: Any, vocab_size: int, device: torch.device) -> torch.Tensor:
    tokens = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    matrix = torch.zeros((vocab_size, len(LETTERS)), dtype=torch.float32)
    for token_id, token in enumerate(tokens):
        text = str(token).replace("▁", " ").replace("Ġ", " ").lstrip()
        while text and text[0] in "'‘’ʼ":
            text = text[1:]
        if not text or not text[0].isalpha():
            continue
        letter = text[0].casefold()
        if letter in LETTERS:
            matrix[token_id, LETTERS.index(letter)] = 1.0
    return matrix.to(device)


def infer_source_letter(tokenizer: Any, token_id: int) -> str:
    text = tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    text = text.strip().lstrip("'‘’ʼ")
    if not text or not text[0].isalpha():
        raise ValueError(f"could not infer a letter from source token {token_id}: {text!r}")
    letter = text[0].casefold()
    if letter not in LETTERS:
        raise ValueError(f"source token {token_id} maps to unsupported letter {letter!r}")
    return letter


def attach_source_letters(tokenizer: Any, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["source_letter"] = infer_source_letter(tokenizer, int(row["x"][int(row["source_position"])]))


def lens_metric_rows(
    logits: torch.Tensor,
    rows: list[dict[str, Any]],
    letter_matrix: torch.Tensor,
) -> list[dict[str, Any]]:
    float_logits = logits.float()
    logprobs = torch.log_softmax(float_logits, dim=-1)
    probs = torch.exp(logprobs)
    gold_ids = torch.tensor([int(row["gold_id"]) for row in rows], device=logits.device, dtype=torch.long)
    rival_ids = torch.tensor([int(row["rival_id"]) for row in rows], device=logits.device, dtype=torch.long)
    letter_ids = torch.tensor(
        [LETTERS.index(str(row["source_letter"])) for row in rows], device=logits.device, dtype=torch.long
    )
    gold_logits = float_logits.gather(1, gold_ids[:, None]).squeeze(1)
    rival_logits = float_logits.gather(1, rival_ids[:, None]).squeeze(1)
    ranks = (float_logits > gold_logits[:, None]).sum(dim=1) + 1
    letter_probs = probs @ letter_matrix
    valid_mass = letter_probs.gather(1, letter_ids[:, None]).squeeze(1)
    ranks_cpu = ranks.detach().cpu().tolist()
    gold_cpu = gold_logits.detach().cpu().tolist()
    rival_cpu = rival_logits.detach().cpu().tolist()
    mass_cpu = valid_mass.detach().cpu().tolist()
    margin_cpu = (gold_logits - rival_logits).detach().cpu().tolist()
    rows_out = []
    for index, row in enumerate(rows):
        rows_out.append(
            {
                "row_index": int(row["row_index"]),
                "gold_rank": int(ranks_cpu[index]),
                "gold_logit": float(gold_cpu[index]),
                "rival_logit": float(rival_cpu[index]),
                "margin": float(margin_cpu[index]),
                "letter_valid_mass": float(mass_cpu[index]),
            }
        )
    return rows_out


def run_lens_adapter(
    model: Any,
    text_model: Any,
    rows: list[dict[str, Any]],
    adapter: str,
    pad_token_id: int,
    device: torch.device,
    norm: Any,
    lm_head: Any,
    softcap: float,
    letter_matrix: torch.Tensor,
    batch_size: int,
    deadline_check: Any = None,
) -> dict[str, Any]:
    layers = tuple(range(len(text_model.layers)))
    final_layer = len(text_model.layers) - 1
    batches = make_length_sorted_batches(rows, batch_size)
    measurements = []
    parity = {"max_abs_logit_diff": 0.0, "passed": True, "tolerance_bf16": BF16_PARITY_TOLERANCE}
    example_forwards = 0
    batch_forwards = 0
    with adapter_context(model, adapter):
        for batch_rows in batches:
            if callable(deadline_check):
                deadline_check()
            width = max(len(row["x"]) for row in batch_rows)
            batch_by_index = {int(row["row_index"]): row for row in batch_rows}
            for branch in ("clean", "true"):
                if callable(deadline_check):
                    deadline_check()
                sequences = [branch_sequence(row, branch) for row in batch_rows]
                encoded, pads = left_pad_batch(sequences, pad_token_id, device, width=width)
                positions = prediction_positions(batch_rows, pads)
                with output_capture_context(text_model, layers, positions) as capture_records:
                    output = causal_forward(model, encoded)
                require_one_hook_call(capture_records, "lens output capture")
                native = select_prediction_logits(output.logits, positions)
                del output
                for layer in layers:
                    captured = capture_records[layer].captured
                    manual = exact_softcap_readout(captured, norm, lm_head, float(softcap))
                    if layer == final_layer:
                        diff = float((manual.float() - native.float()).abs().max().detach().cpu().item())
                        parity["max_abs_logit_diff"] = max(float(parity["max_abs_logit_diff"]), diff)
                        if diff > BF16_PARITY_TOLERANCE:
                            raise RuntimeError(
                                f"lens final-layer readout parity failed at {diff:.6f} logits "
                                f"(tolerance {BF16_PARITY_TOLERANCE})"
                            )
                        parity["passed"] = bool(parity["passed"]) and diff <= BF16_PARITY_TOLERANCE
                    for metric in lens_metric_rows(manual, batch_rows, letter_matrix):
                        source_row = batch_by_index[int(metric["row_index"])]
                        metric.update(
                            {
                                "adapter": adapter,
                                "branch": branch,
                                "layer": int(layer),
                                "id": str(source_row["id"]),
                                "group": str(source_row["group"]),
                                "domain": str(source_row["domain"]),
                                "pool": int(source_row["pool"]),
                            }
                        )
                        measurements.append(metric)
                example_forwards += len(batch_rows)
                batch_forwards += 1
    return {
        "adapter": adapter,
        "measurements": measurements,
        "readout_parity": parity,
        "example_forwards": example_forwards,
        "batch_forwards": batch_forwards,
        "layers": list(layers),
    }


def attention_layer_selection(text_config: Any) -> tuple[list[int], int]:
    num_layers = int(text_config.num_hidden_layers)
    first_shared = num_layers - int(getattr(text_config, "num_kv_shared_layers", 0))
    layer_types = list(getattr(text_config, "layer_types", []))
    if len(layer_types) != num_layers:
        raise ValueError("text config layer_types do not match num_hidden_layers")
    full = [index for index, kind in enumerate(layer_types) if kind == "full_attention"]
    wanted = sorted(set(full + [13, 14]))
    if any(layer >= num_layers for layer in wanted):
        raise ValueError("attention layer selection exceeds the model depth")
    return wanted, first_shared


def select_attention_rows(rows: list[dict[str, Any]], total: int = 64, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    per_domain = total // 2
    per_pool = per_domain // 2
    selected = []
    selected_ids = set()
    for domain in ("chat", "service"):
        domain_rows = [row for row in rows if row["domain"] == domain]
        for pool in (0, 1):
            eligible = sorted((row for row in domain_rows if int(row["pool"]) == pool), key=lambda row: str(row["id"]))
            take = min(per_pool, len(eligible))
            chosen = rng.sample(eligible, take) if take < len(eligible) else list(eligible)
            for row in chosen:
                selected_ids.add(str(row["id"]))
            selected.extend(chosen)
        shortage = per_domain - sum(1 for row in selected if row["domain"] == domain)
        if shortage > 0:
            remainder = sorted((row for row in domain_rows if str(row["id"]) not in selected_ids), key=lambda row: str(row["id"]))
            selected.extend(rng.sample(remainder, min(shortage, len(remainder))))
    if len(selected) > total:
        selected = selected[:total]
    return sorted(selected, key=lambda row: (str(row["domain"]), int(row["pool"]), str(row["id"])))


def attention_measurements(
    attentions: Any,
    batch_rows: list[dict[str, Any]],
    pads: list[int],
    layers: list[int],
) -> list[dict[str, Any]]:
    source = edited_source_positions(batch_rows, pads)
    sham = sham_positions(batch_rows, pads)
    pred = prediction_positions(batch_rows, pads)
    rows = []
    for batch_index, row in enumerate(batch_rows):
        for layer in layers:
            attention = attentions[int(layer)]
            if attention.ndim != 4:
                raise ValueError(f"attention at layer {layer} must have batch, head, query and key dimensions")
            if attention.shape[0] != len(batch_rows) or int(pred[batch_index]) >= attention.shape[2]:
                raise ValueError(f"attention at layer {layer} does not cover the prediction position")
            weights = attention[batch_index, :, int(pred[batch_index]), :].mean(dim=0).float().detach().cpu().tolist()
            rows.append(
                {
                    "row_index": int(row["row_index"]),
                    "id": str(row["id"]),
                    "group": str(row["group"]),
                    "domain": str(row["domain"]),
                    "pool": int(row["pool"]),
                    "layer": int(layer),
                    "prediction_position": int(pred[batch_index]),
                    "edited_source_mass": float(weights[int(source[batch_index])]),
                    "sham_source_mass": float(weights[int(sham[batch_index])]),
                    "attention_mass_sum": float(sum(weights)),
                }
            )
    return rows


def attention_setter(model: Any) -> Any:
    direct = getattr(model, "set_attn_implementation", None)
    if callable(direct):
        return direct
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        return getattr(get_base(), "set_attn_implementation", None)
    return None


def run_attention_adapter(
    model: Any,
    text_config: Any,
    rows: list[dict[str, Any]],
    adapter: str,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 4,
    deadline_check: Any = None,
) -> dict[str, Any]:
    layers, first_shared = attention_layer_selection(text_config)
    batches = make_length_sorted_batches(rows, batch_size)
    measurements = []
    example_forwards = 0
    batch_forwards = 0
    with adapter_context(model, adapter):
        for batch_rows in batches:
            if callable(deadline_check):
                deadline_check()
            width = max(len(row["x"]) for row in batch_rows)
            for branch in ("clean", "true"):
                if callable(deadline_check):
                    deadline_check()
                sequences = [branch_sequence(row, branch) for row in batch_rows]
                encoded, pads = left_pad_batch(sequences, pad_token_id, device, width=width)
                output = causal_forward(model, encoded, output_attentions=True)
                if output.attentions is None:
                    raise ValueError("model did not return attention weights; eager attention is required")
                batch_measurements = attention_measurements(output.attentions, batch_rows, pads, layers)
                for row in batch_measurements:
                    row["branch"] = branch
                measurements.extend(batch_measurements)
                example_forwards += len(batch_rows)
                batch_forwards += 1
                del output
    for row in measurements:
        row["adapter"] = adapter
    return {
        "adapter": adapter,
        "layers": layers,
        "first_kv_shared_layer": first_shared,
        "measurements": measurements,
        "example_forwards": example_forwards,
        "batch_forwards": batch_forwards,
    }


def validate_causal_document(document: dict[str, Any]) -> None:
    required = {"schema", "experiment", "base_model", "revision", "inputs", "runtime", "validity", "rules", "flips", "adapters", "rows"}
    missing = sorted(required - set(document))
    if missing:
        raise ValueError(f"causal document is missing keys {missing}")
    if int(document["schema"]) != 2:
        raise ValueError("causal document schema must be 2")


def validate_probe_summary(document: dict[str, Any]) -> None:
    required = {"schema", "experiment", "status", "artifacts", "adapter_sha256", "decision_rules", "time", "cost"}
    missing = sorted(required - set(document))
    if missing:
        raise ValueError(f"probe summary is missing keys {missing}")
    if int(document["schema"]) != 2:
        raise ValueError("probe summary schema must be 2")
