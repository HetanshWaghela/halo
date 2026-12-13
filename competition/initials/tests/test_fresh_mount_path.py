import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition.initials.scripts import modal_serve

GRID_PATH = Path("competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json")
PINNED_RELATIVE = Path("adapters/round10/friday-instruction-tail/checkpoint-1024")


class MountedVolumePathTest(unittest.TestCase):
    """The volume mount point can be a link to another directory, as it is inside the remote container."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        real = base / "volume-backing"
        (real / PINNED_RELATIVE).mkdir(parents=True)
        self.mount = base / "mnt-halo"
        self.mount.symlink_to(real, target_is_directory=True)
        self.pinned = self.mount / PINNED_RELATIVE
        document = json.loads(GRID_PATH.read_text(encoding="utf-8"))
        tail = [run for run in document["runs"] if run["model"] != "base"]
        self.assertEqual(1, len(tail))
        tail[0]["model"] = str(self.pinned)
        self.grid = base / "grid.json"
        self.grid.write_text(json.dumps(document), encoding="utf-8")
        self.patches = [
            mock.patch.object(modal_serve, "VOLUME_ROOT", self.mount),
            mock.patch.object(modal_serve, "PINNED_FRESH_ADAPTER", self.pinned),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temporary.cleanup()

    def test_resolved_volume_path_differs_from_the_mount_path(self):
        spec = modal_serve.resolve_model(str(self.pinned))
        self.assertNotEqual(self.pinned, Path(spec["adapter"]))

    def test_no_nominee_grid_accepts_the_pinned_adapter_through_a_linked_mount(self):
        entries = modal_serve.load_grid(self.grid)
        modal_serve.validate_no_nominee_fresh_grid(entries)

    def test_pinned_adapter_through_a_linked_mount_is_not_a_candidate(self):
        entries = modal_serve.load_grid(self.grid)
        self.assertFalse(modal_serve.fresh_grid_has_candidate(entries))

    def test_pinned_adapter_through_a_linked_mount_is_the_tail_system(self):
        spec = {"adapter": modal_serve.resolve_model(str(self.pinned))["adapter"], "tag": "renamed"}
        self.assertEqual("tail", modal_serve.fresh_adapter_system(spec))

    def test_a_different_adapter_through_the_same_mount_is_still_refused(self):
        other = self.mount / "adapters/round10/other-run/checkpoint-1024"
        other.mkdir(parents=True)
        document = json.loads(self.grid.read_text(encoding="utf-8"))
        for run in document["runs"]:
            if run["model"] != "base":
                run["model"] = str(other)
        self.grid.write_text(json.dumps(document), encoding="utf-8")
        entries = modal_serve.load_grid(self.grid)
        with self.assertRaisesRegex(ValueError, "extra or dummy system: candidate"):
            modal_serve.validate_no_nominee_fresh_grid(entries)
        self.assertTrue(modal_serve.fresh_grid_has_candidate(entries))


if __name__ == "__main__":
    unittest.main()
