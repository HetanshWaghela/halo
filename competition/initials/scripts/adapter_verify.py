"""Adapter file hash verification."""

from pathlib import Path

from competition.initials.evaluation.jsonl import sha256_file

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


def adapter_hashes(path: str | Path) -> dict[str, str]:
    adapter = Path(path)
    return {
        ADAPTER_CONFIG: sha256_file(adapter / ADAPTER_CONFIG),
        ADAPTER_WEIGHTS: sha256_file(adapter / ADAPTER_WEIGHTS),
    }


def verify_adapter_hashes(path: str | Path, expected: dict[str, str]) -> dict[str, str]:
    adapter = Path(path)
    missing = [name for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS) if not (adapter / name).is_file()]
    if missing:
        raise FileNotFoundError(f"adapter {adapter} is missing {', '.join(missing)}")
    actual = adapter_hashes(adapter)
    mismatches = {
        name: {"expected": expected.get(name, ""), "actual": actual[name]}
        for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)
        if expected.get(name) != actual[name]
    }
    if mismatches:
        raise ValueError(f"adapter hash mismatch under {adapter}: {mismatches}")
    return actual


def verify_adapter_weights_hash(path: str | Path, expected_weights_sha256: str) -> dict[str, str]:
    adapter = Path(path)
    weights = adapter / ADAPTER_WEIGHTS
    config = adapter / ADAPTER_CONFIG
    missing = [name for name, file in ((ADAPTER_CONFIG, config), (ADAPTER_WEIGHTS, weights)) if not file.is_file()]
    if missing:
        raise FileNotFoundError(f"adapter {adapter} is missing {', '.join(missing)}")
    actual = adapter_hashes(adapter)
    if actual[ADAPTER_WEIGHTS] != expected_weights_sha256:
        raise ValueError(
            f"adapter weight hash mismatch under {adapter}: "
            f"expected {expected_weights_sha256}, got {actual[ADAPTER_WEIGHTS]}"
        )
    return actual
