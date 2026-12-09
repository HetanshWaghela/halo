import unittest
from pathlib import Path

from competition.initials.evaluation.run import DRAW_COUNT
from competition.initials.scripts import modal_export, modal_serve


class ModalExportTest(unittest.TestCase):
    def test_llama_cpp_pin_is_full_commit_and_hashes(self):
        self.assertEqual(40, len(modal_export.LLAMA_CPP_COMMIT))
        int(modal_export.LLAMA_CPP_COMMIT, 16)
        self.assertIn(modal_export.LLAMA_CPP_COMMIT, modal_export.LLAMA_CPP_SOURCE_URL)
        self.assertIn(modal_export.LLAMA_CPP_RELEASE, modal_export.LLAMA_CPP_BIN_URL)
        for digest in (modal_export.LLAMA_CPP_SOURCE_SHA256, modal_export.LLAMA_CPP_BIN_SHA256):
            self.assertEqual(64, len(digest))
            int(digest, 16)

    def test_merge_command_uses_export_script(self):
        adapter = Path("/mnt/halo/checkpoints/abc123/initials-main-lr1/checkpoint-13241")
        merged = Path("/mnt/halo/export/run/merged")
        command = modal_export.merge_command(adapter, merged)
        self.assertEqual(["bash", "competition/initials/export/merge.sh"], command[:2])
        self.assertEqual(str(adapter), command[2])
        self.assertEqual(str(merged), command[3])

    def test_quantize_command_uses_export_script(self):
        merged = Path("/mnt/halo/export/run/merged")
        output = Path("/mnt/halo/export/run")
        command = modal_export.quantize_command(merged, output)
        self.assertEqual(["bash", "competition/initials/export/quantize.sh"], command[:2])
        self.assertEqual(str(merged), command[2])
        self.assertEqual(str(output), command[3])

    def test_llama_server_parallel_slots_cover_draw_count(self):
        gguf = Path("/mnt/halo/export/run/model-q4_k_m.gguf")
        command = modal_export.llama_server_command(gguf, 8401)
        self.assertEqual(str(modal_export.LLAMA_CACHE / "llama-server"), command[0])
        self.assertEqual(str(gguf), command[command.index("-m") + 1])
        parallel = int(command[command.index("-np") + 1])
        self.assertGreaterEqual(parallel, DRAW_COUNT)
        self.assertEqual("127.0.0.1", command[command.index("--host") + 1])
        self.assertEqual("8401", command[command.index("--port") + 1])

    def test_vllm_merged_command_serves_local_path_without_revision(self):
        merged = Path("/mnt/halo/export/run/merged")
        command = modal_export.vllm_merged_command(merged, 8400)
        self.assertEqual("vllm", command[0])
        self.assertEqual(str(merged), command[2])
        self.assertNotIn("--revision", command)
        self.assertEqual("merged", command[command.index("--served-model-name") + 1])
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertEqual("gemma4", command[command.index("--tool-call-parser") + 1])

    def test_parity_command_carries_seed_items_and_endpoints(self):
        command = modal_export.parity_command(
            Path("/workspace/data/dev.jsonl"), "http://127.0.0.1:8400", "http://127.0.0.1:8401", Path("/out/parity")
        )
        self.assertEqual("competition/initials/export/parity.py", command[1])
        self.assertEqual(str(modal_export.SEED), command[command.index("--seed") + 1])
        self.assertEqual(str(modal_export.PARITY_ITEMS), command[command.index("--items") + 1])
        self.assertEqual("http://127.0.0.1:8400", command[command.index("--merged-url") + 1])
        self.assertEqual("http://127.0.0.1:8401", command[command.index("--gguf-url") + 1])
        self.assertEqual("merged", command[command.index("--merged-model") + 1])
        self.assertEqual("gguf", command[command.index("--gguf-model") + 1])

    def test_parity_table_lists_systems_and_artifacts(self):
        document = {
            "parity": {
                "items": 300,
                "systems": {
                    "merged": {"exact@3_hits": 210, "exact@3_rate": 0.7},
                    "gguf": {"exact@3_hits": 204, "exact@3_rate": 0.68},
                },
                "delta_points": 2.0,
            },
            "artifacts": [{"file": "model-q4_k_m.gguf", "bytes": 123, "sha256": "ab" * 32}],
        }
        table = modal_export.parity_table(document)
        self.assertIn("210/300", table)
        self.assertIn("204/300", table)
        self.assertIn("2.00 points", table)
        self.assertIn("model-q4_k_m.gguf", table)

    def test_volume_and_seed_match_serve_lane(self):
        self.assertEqual(modal_serve.VOLUME_NAME, modal_export.VOLUME_NAME)
        self.assertEqual(modal_serve.SEED, modal_export.SEED)
        self.assertEqual(300, modal_export.PARITY_ITEMS)


if __name__ == "__main__":
    unittest.main()


class ParityFileTest(unittest.TestCase):
    def test_q4_keeps_its_folder_and_others_get_their_own(self):
        self.assertEqual(modal_export.parity_dir_name("model-q4_k_m.gguf"), "parity")
        self.assertEqual(modal_export.parity_dir_name("model-q5_k_m.gguf"), "parity-q5_k_m")
        self.assertEqual(modal_export.parity_dir_name("model-f16.gguf"), "parity-f16")
        self.assertEqual(modal_export.parity_dir_name("model-q8_0.gguf"), "parity-q8_0")
        self.assertEqual(
            modal_export.GGUF_FILES,
            {"model-f16.gguf", "model-q4_k_m.gguf", "model-q5_k_m.gguf", "model-q6_k.gguf", "model-q8_0.gguf"},
        )
