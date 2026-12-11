"""Shared Modal checkpoint-volume link helpers."""

from pathlib import Path


def link_checkpoints(
    commit: str,
    checkpoint_root: Path = Path("/mnt/halo/checkpoints"),
    link: Path = Path("/tmp/initials-checkpoints"),
) -> Path:
    """Point the recipes' checkpoint folder at the run volume, so a crash keeps every saved step."""
    target = checkpoint_root / commit[:12]
    target.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target, target_is_directory=True)
    return target
