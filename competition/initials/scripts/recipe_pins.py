"""Sidecar data-hash pin paths shared by the training launchers."""

from pathlib import Path


def data_hash_pin_path(recipe: Path) -> Path:
    name = recipe.name
    for suffix in (".yaml", ".yml"):
        if name.endswith(suffix):
            return recipe.with_name(name[: -len(suffix)] + ".data-sha256.json")
    return recipe.with_name(name + ".data-sha256.json")
