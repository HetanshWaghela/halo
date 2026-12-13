import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.evaluation.jsonl import write_json
from competition.initials.scripts.analyze_prospective import TAIL_ADAPTER_PATH, is_pinned_tail_adapter_path
from competition.initials.tests.test_analyze_prospective import (
    TRAINED_TAG,
    analyze_with_exposure,
    write_analysis_fixture,
)

VOLUME_BACKED_TAIL = "/__modal/volumes/vo-zEiNbM9wXqfDZzOpKpsiGd/adapters/round10/friday-instruction-tail/checkpoint-1024"


def rewrite_tail_paths(artifacts: Path, path: str) -> int:
    rewritten = 0
    for summary_path in artifacts.rglob("summary.json"):
        if "smoke" in summary_path.parts:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("model") == TRAINED_TAG and isinstance(summary.get("adapter"), dict):
            summary["adapter"]["path"] = path
            write_json(summary_path, summary)
            rewritten += 1
    return rewritten


class VolumeBackedTailPathTest(unittest.TestCase):
    """The remote container records the adapter path through the directory its volume mount resolves to."""

    def test_pattern_accepts_only_the_pin_or_its_volume_backing_form(self):
        self.assertTrue(is_pinned_tail_adapter_path(TAIL_ADAPTER_PATH))
        self.assertTrue(is_pinned_tail_adapter_path(VOLUME_BACKED_TAIL))
        for wrong in (
            "",
            "/wrong",
            VOLUME_BACKED_TAIL.replace("checkpoint-1024", "checkpoint-512"),
            VOLUME_BACKED_TAIL.replace("friday-instruction-tail", "other-run"),
            VOLUME_BACKED_TAIL + "/",
            "/__modal/volumes/vo-x/../adapters/round10/friday-instruction-tail/checkpoint-1024",
            "/tmp" + VOLUME_BACKED_TAIL,
        ):
            with self.subTest(wrong):
                self.assertFalse(is_pinned_tail_adapter_path(wrong))

    def test_analysis_completes_when_every_tail_cell_records_the_volume_backing_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            self.assertGreater(rewrite_tail_paths(artifacts, VOLUME_BACKED_TAIL), 0)
            analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertTrue((root / "analysis.json").is_file())

    def test_a_different_checkpoint_through_the_volume_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            rewrite_tail_paths(artifacts, VOLUME_BACKED_TAIL.replace("checkpoint-1024", "checkpoint-512"))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")


if __name__ == "__main__":
    unittest.main()
