"""Materialize round-10 scaled adapters inside the shared Modal volume."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import modal

from competition.initials.evaluation.jsonl import write_json
from competition.initials.scripts import modal_serve
from competition.initials.scripts.scale_adapter import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    RECEIPT,
    scale_adapter,
    sha256_file,
)

app = modal.App("initials-scale-adapters")

PARENT_ADAPTER = Path("/mnt/halo/checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252")
OUTPUT_ROOT = Path("/mnt/halo/adapters/round10")
SCALE_SPECS = (
    {"name": "initials-v3-checkpoint-13252-uniform075", "lambda": 0.75, "upper_mlp_layers": None},
    {"name": "initials-v3-checkpoint-13252-uniform080", "lambda": 0.8, "upper_mlp_layers": None},
    {"name": "initials-v3-checkpoint-13252-uniform085", "lambda": 0.85, "upper_mlp_layers": None},
    {"name": "initials-v3-checkpoint-13252-upper-mlp15-34-060", "lambda": 0.6, "upper_mlp_layers": (15, 34)},
    {"name": "initials-v3-checkpoint-13252-upper-mlp15-34-075", "lambda": 0.75, "upper_mlp_layers": (15, 34)},
)


def selection_for(spec: dict[str, Any]) -> dict[str, Any]:
    upper = spec.get("upper_mlp_layers")
    if upper is None:
        return {"kind": "uniform"}
    return {"kind": "upper-mlp", "first_layer": int(upper[0]), "last_layer": int(upper[1])}


def validate_existing_output(target: Path, spec: dict[str, Any], input_hashes: dict[str, str]) -> dict[str, Any]:
    receipt_path = target / RECEIPT
    if not receipt_path.is_file():
        raise ValueError(f"{target} already exists without {RECEIPT}; remove it manually before retrying")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("operation") != "peft_lora_b_scale":
        raise ValueError(f"{target} holds an unrelated scale receipt")
    if not math.isclose(float(receipt.get("lambda", -1.0)), float(spec["lambda"]), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{target} has the wrong lambda in {RECEIPT}")
    if receipt.get("selection") != selection_for(spec):
        raise ValueError(f"{target} has the wrong tensor selection in {RECEIPT}")
    if receipt.get("input_sha256") != input_hashes:
        raise ValueError(f"{target} was not scaled from the pinned parent adapter")
    output_hashes = {
        ADAPTER_CONFIG: sha256_file(target / ADAPTER_CONFIG),
        ADAPTER_WEIGHTS: sha256_file(target / ADAPTER_WEIGHTS),
    }
    if receipt.get("output_sha256") != output_hashes:
        raise ValueError(f"{target} output files do not match {RECEIPT}")
    return receipt


def materialize_scale_adapters_in_volume(
    parent_adapter: Path = PARENT_ADAPTER,
    output_root: Path = OUTPUT_ROOT,
    expected_input_weight_sha256: str = "",
) -> dict[str, Any]:
    started = time.time()
    input_hashes = {
        ADAPTER_CONFIG: sha256_file(parent_adapter / ADAPTER_CONFIG),
        ADAPTER_WEIGHTS: sha256_file(parent_adapter / ADAPTER_WEIGHTS),
    }
    if expected_input_weight_sha256 and input_hashes[ADAPTER_WEIGHTS] != expected_input_weight_sha256:
        raise ValueError(
            "pinned parent adapter weight hash mismatch: "
            f"expected {expected_input_weight_sha256}, got {input_hashes[ADAPTER_WEIGHTS]}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    for spec in SCALE_SPECS:
        target = output_root / str(spec["name"])
        if target.exists():
            receipt = validate_existing_output(target, spec, input_hashes)
            reused = True
        else:
            receipt = scale_adapter(
                parent_adapter,
                target,
                float(spec["lambda"]),
                upper_mlp_layers=spec.get("upper_mlp_layers"),
            )
            reused = False
        outputs.append(
            {
                "name": spec["name"],
                "path": str(target),
                "lambda": float(spec["lambda"]),
                "selection": selection_for(spec),
                "reused": reused,
                "adapter_config_sha256": receipt["output_sha256"][ADAPTER_CONFIG],
                "adapter_model_sha256": receipt["output_sha256"][ADAPTER_WEIGHTS],
                "receipt": str(target / RECEIPT),
            }
        )
    manifest = {
        "schema": 1,
        "kind": "round10-scaled-adapters",
        "parent_adapter": {"path": str(parent_adapter), "sha256": input_hashes},
        "outputs": outputs,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    manifest_path = output_root / "scale-adapters.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


@app.function(
    image=modal_serve.image, cpu=1.0, memory=4096, volumes={"/mnt/halo": modal_serve.volume}, timeout=30 * 60
)
def materialize_scale_adapters(expected_input_weight_sha256: str = "") -> dict[str, Any]:
    os.chdir("/workspace")
    manifest = materialize_scale_adapters_in_volume(expected_input_weight_sha256=expected_input_weight_sha256)
    modal_serve.volume.commit()
    return manifest


@app.local_entrypoint()
def main(expected_input_weight_sha256: str = "") -> None:
    manifest = materialize_scale_adapters.remote(expected_input_weight_sha256)
    print(json.dumps({"manifest": manifest["manifest"]["path"], "outputs": manifest["outputs"]}, indent=2))
