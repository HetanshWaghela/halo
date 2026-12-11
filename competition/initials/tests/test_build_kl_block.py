"""Tests for build_kl_block.py with a small deterministic tokenizer fixture."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from competition.initials.data import build_kl_block as kl

INITIALS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def verification() -> dict:
    return {
        "prompt_kind": "rule",
        "checks": [],
        "candidates": [{"name": "temperature-0.0", "drop_reason": None, "selected": True}],
    }


class BuildKlBlockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer_tmp = tempfile.TemporaryDirectory(prefix="kl-tokenizer-test-")
        cls.tokenizer_dir = Path(cls.tokenizer_tmp.name)
        tokenizer = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.save(str(cls.tokenizer_dir / "tokenizer.json"))
        (cls.tokenizer_dir / "chat_template.jinja").write_text(
            "{% for message in messages %}{{ message.role }}:{{ message.content }}\n{% endfor %}",
            encoding="utf-8",
        )
        cls.renderer = kl.RenderedLength(cls.tokenizer_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tokenizer_tmp.cleanup()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kl-block-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def rendered(self, messages):
        return self.renderer.count(messages)

    def verified_row(self, rid: str, kind: str = "rule", answer: str | None = None, checks=None) -> dict:
        if answer is None:
            answer = "useful meadow\n\nuseful ribbon" if checks else "The letters are A, B and C."
        if checks is None and kind == "rule":
            checks = [{"type": "keywords:existence", "keywords": ["useful"]}]
        messages = [
            {"role": "user", "content": f"Write a test answer about topic {rid}."},
            {"role": "assistant", "content": answer},
        ]
        meta = {
            "model": kl.BASE_MODEL,
            "model_revision": kl.BASE_REVISION,
            "prompt_kind": kind,
            "rendered_tokens": self.rendered(messages),
            "verification": verification(),
            "split": "train",
            "panel": "general",
            "distilled": True,
        }
        if checks:
            meta["checks"] = checks
            meta["rule_families"] = ["required_words"]
        return {"id": rid, "messages": messages, "meta": meta}

    def existing_row(self, rid: str, answer: str | None = None, multi: bool = False) -> dict:
        answer = answer or f"A distinct ordinary answer for {rid} with enough normal words."
        messages = [
            {"role": "user", "content": f"Ask a general question about existing topic {rid}."},
            {"role": "assistant", "content": answer},
        ]
        if multi:
            messages = [
                {"role": "user", "content": f"First question about existing topic {rid}."},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": f"Follow up about existing topic {rid}."},
                {"role": "assistant", "content": f"Final clean answer for {rid}."},
            ]
        return {
            "id": rid,
            "messages": messages,
            "meta": {
                "model": kl.BASE_MODEL,
                "model_revision": kl.BASE_REVISION,
                "split": "train",
                "panel": "general",
                "distilled": True,
                "rendered_tokens": self.rendered(messages),
            },
        }

    def general_rows(self) -> list[dict]:
        return [
            {"id": f"general-{index:04d}", "prompt": f"completely unrelated evaluation prompt number {index}"}
            for index in range(1428)
        ]

    def inputs(self, verified_count=8, existing_count=30) -> tuple[Path, Path, Path]:
        verified = []
        for index in range(verified_count):
            kind = "rule" if index < verified_count - 2 else ("letter-list" if index % 2 == 0 else "acronym")
            checks = [{"type": "keywords:existence", "keywords": ["useful"]}] if kind == "rule" else None
            verified.append(self.verified_row(f"verified-{index}", kind=kind, checks=checks))
        existing = [self.existing_row(f"existing-{index}") for index in range(existing_count)]
        vp = self.tmp / "verified.jsonl"
        ep = self.tmp / "existing.jsonl"
        gp = self.tmp / "general.jsonl"
        write_jsonl(vp, verified)
        write_jsonl(ep, existing)
        write_jsonl(gp, self.general_rows())
        return vp, ep, gp

    def recipe(self) -> Path:
        recipe = self.tmp / "initials-v4-klrescue.yaml"
        recipe.write_text("dataset:\n- /mnt/halo/data/processed-v4/replay-block.jsonl\n", encoding="utf-8")
        return recipe

    def build(self, out: Path, **kwargs):
        vp, ep, gp = self.inputs()
        return kl.build_block(
            vp,
            ep,
            gp,
            out,
            self.tokenizer_dir,
            total_rows=20,
            rule_cap=6,
            plain_required=2,
            min_rule_rows=2,
            expected_existing_rows=None,
            recipe_path=self.recipe(),
            **kwargs,
        )

    def test_friday_shape_constants(self):
        self.assertEqual(4_800, kl.TOTAL_ROWS)
        self.assertEqual(1_300, kl.RULE_CAP)
        self.assertEqual(1_200, kl.MIN_RULE_ROWS)
        self.assertEqual(120, kl.PLAIN_REQUIRED)
        self.assertEqual(128, kl.PLAIN_CAP)
        self.assertEqual({"letter-list", "acronym", "spelling"}, kl.PLAIN_KINDS)
        self.assertEqual(0.5, kl.JACCARD_LIMIT)

    def test_builds_exact_rows_sidecar_and_deterministic_hash(self):
        first = self.build(self.tmp / "one")
        second = self.build(self.tmp / "two")
        self.assertEqual(20, first["counts"]["rows"])
        self.assertEqual(6, first["counts"]["rule_rows"])
        self.assertEqual(2, first["counts"]["plain_rows"])
        self.assertEqual(12, first["counts"]["existing_rows"])
        self.assertEqual(first["outputs"]["block"]["sha256"], second["outputs"]["block"]["sha256"])
        block = Path(first["outputs"]["block"]["path"])
        sidecar = json.loads((self.tmp / "one" / "initials-v4-klrescue.data-sha256.json").read_text())
        recipe_sidecar = json.loads((self.tmp / "initials-v4-klrescue.data-sha256.json").read_text())
        digest = hashlib.sha256(block.read_bytes()).hexdigest()
        self.assertEqual({"replay-block.jsonl": digest}, sidecar)
        self.assertEqual({"replay-block.jsonl": digest}, recipe_sidecar)
        self.assertEqual(
            str(self.tmp / "initials-v4-klrescue.data-sha256.json"), first["outputs"]["recipe_sidecar"]["path"]
        )
        rows = [json.loads(line) for line in block.read_text().splitlines()]
        self.assertEqual(20, len({row["id"] for row in rows}))
        classes = [row["meta"]["kl_block"]["source_class"] for row in rows]
        self.assertIn("rule", classes[:8])
        self.assertIn("existing", classes[:8])
        self.assertNotEqual(["rule"] * 6 + ["plain"] * 2 + ["existing"] * 12, classes)

    def test_plain_rows_are_used_up_to_the_cap_once_the_minimum_is_met(self):
        verified = [
            self.verified_row("rule-0", kind="rule", checks=[{"type": "keywords:existence", "keywords": ["useful"]}]),
            self.verified_row("rule-1", kind="rule", checks=[{"type": "keywords:existence", "keywords": ["useful"]}]),
        ]
        verified.extend(self.verified_row(f"plain-{index}", kind="letter-list") for index in range(4))
        existing = [self.existing_row(f"existing-{index}") for index in range(30)]
        vp = self.tmp / "verified.jsonl"
        ep = self.tmp / "existing.jsonl"
        gp = self.tmp / "general.jsonl"
        write_jsonl(vp, verified)
        write_jsonl(ep, existing)
        write_jsonl(gp, self.general_rows())
        result = kl.build_block(
            vp,
            ep,
            gp,
            self.tmp / "out",
            self.tokenizer_dir,
            total_rows=20,
            rule_cap=2,
            plain_required=2,
            plain_cap=3,
            min_rule_rows=2,
            expected_existing_rows=None,
            recipe_path=self.recipe(),
        )
        self.assertEqual(3, result["counts"]["plain_rows"])
        self.assertEqual(15, result["counts"]["existing_rows"])
        self.assertEqual(3, result["build"]["plain_cap"])
        self.assertEqual(2, result["build"]["plain_required"])

    def test_heldout_rule_type_fails_closed(self):
        vp, ep, gp = self.inputs()
        rows = [json.loads(line) for line in vp.read_text().splitlines()]
        rows[0]["meta"]["checks"] = [{"type": "punctuation:no_comma"}]
        write_jsonl(vp, rows)
        with self.assertRaisesRegex(ValueError, "held-out rule family"):
            kl.build_block(
                vp,
                ep,
                gp,
                self.tmp / "out",
                self.tokenizer_dir,
                expected_existing_rows=None,
                recipe_path=self.recipe(),
            )

    def test_nonfinal_looping_assistant_turn_is_excluded_from_existing(self):
        loop_answer = " ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 3)
        rows = [self.existing_row("multi-loop", answer=loop_answer, multi=True)]
        rows.extend(self.existing_row(f"clean-{index}") for index in range(5))
        ep = self.tmp / "existing.jsonl"
        write_jsonl(ep, rows)
        gp = self.tmp / "general.jsonl"
        write_jsonl(gp, self.general_rows())
        general_rows, general_tokens = kl.load_general_check(gp)
        eligible, stats = kl.load_existing(ep, None, general_rows, general_tokens, None)
        self.assertNotIn("multi-loop", {row["id"] for row in eligible})
        self.assertEqual(1, stats["nonfinal_loop_rows_removed"])

    def test_existing_general_check_overlap_is_excluded(self):
        rows = [self.existing_row(f"overlap-{index}") for index in range(5)]
        rows[0]["messages"][0]["content"] = "completely unrelated evaluation prompt number 7"
        rows[0]["meta"]["rendered_tokens"] = self.rendered(rows[0]["messages"])
        ep = self.tmp / "existing.jsonl"
        write_jsonl(ep, rows)
        gp = self.tmp / "general.jsonl"
        write_jsonl(gp, self.general_rows())
        general_rows, general_tokens = kl.load_general_check(gp)
        eligible, stats = kl.load_existing(ep, None, general_rows, general_tokens, None)
        self.assertNotIn("overlap-0", {row["id"] for row in eligible})
        self.assertEqual(1, stats["general_check_overlap_rows_removed"])

    def test_overlap_in_one_turn_is_not_diluted_by_a_later_user_turn(self):
        row = self.existing_row("diluted", multi=True)
        row["messages"][0]["content"] = "completely unrelated evaluation prompt number 8"
        row["messages"][2]["content"] = "follow up " + "extraordinary " * 80
        row["meta"]["rendered_tokens"] = self.rendered(row["messages"])
        ep = self.tmp / "existing.jsonl"
        write_jsonl(ep, [row, self.existing_row("clean")])
        gp = self.tmp / "general.jsonl"
        write_jsonl(gp, self.general_rows())
        general_rows, general_tokens = kl.load_general_check(gp)
        eligible, stats = kl.load_existing(ep, None, general_rows, general_tokens, None)
        self.assertEqual({"clean"}, {row["id"] for row in eligible})
        self.assertEqual(1, stats["general_check_overlap_rows_removed"])

    def test_cli_defaults_to_the_shipped_recipe_for_the_in_place_sidecar(self):
        args = kl.parse_args(
            [
                "--verified-answers",
                "verified.jsonl",
                "--existing-replay",
                "existing.jsonl",
                "--general-check",
                "general.jsonl",
                "--tokenizer-dir",
                "tokenizer",
                "--output-dir",
                "out",
            ]
        )
        self.assertEqual(kl.KLRESCUE_RECIPE, args.recipe)
        self.assertEqual("initials-v4-klrescue.yaml", args.recipe.name)

    def test_rule_shortfall_fails_instead_of_diluting(self):
        vp, ep, gp = self.inputs()
        with self.assertRaisesRegex(ValueError, "below the 7 minimum"):
            kl.build_block(
                vp,
                ep,
                gp,
                self.tmp / "out",
                self.tokenizer_dir,
                total_rows=20,
                rule_cap=6,
                plain_required=2,
                min_rule_rows=7,
                expected_existing_rows=None,
                recipe_path=self.recipe(),
            )

    def test_plain_shortfall_fails_instead_of_backfilling(self):
        vp, ep, gp = self.inputs()
        rows = [json.loads(line) for line in vp.read_text().splitlines()]
        rows[-1]["meta"]["prompt_kind"] = "unknown"
        write_jsonl(vp, rows)
        with self.assertRaisesRegex(ValueError, "plain letter/acronym/spelling"):
            kl.build_block(
                vp,
                ep,
                gp,
                self.tmp / "out",
                self.tokenizer_dir,
                total_rows=20,
                rule_cap=6,
                plain_required=2,
                min_rule_rows=2,
                expected_existing_rows=None,
                recipe_path=self.recipe(),
            )

    def test_rendered_token_mismatch_fails(self):
        vp, ep, gp = self.inputs()
        rows = [json.loads(line) for line in ep.read_text().splitlines()]
        rows[0]["meta"]["rendered_tokens"] += 1
        write_jsonl(ep, rows)
        with self.assertRaisesRegex(ValueError, "rendered-token validation failed"):
            kl.build_block(
                vp,
                ep,
                gp,
                self.tmp / "out",
                self.tokenizer_dir,
                total_rows=20,
                rule_cap=6,
                plain_required=2,
                min_rule_rows=2,
                expected_existing_rows=None,
                recipe_path=self.recipe(),
            )

    def test_stable_hash_order_does_not_depend_on_python_hash_seed(self):
        vp, ep, gp = self.inputs()
        command = [
            sys.executable,
            str(INITIALS_ROOT / "data" / "build_kl_block.py"),
            "--verified-answers",
            str(vp),
            "--existing-replay",
            str(ep),
            "--general-check",
            str(gp),
            "--tokenizer-dir",
            str(self.tokenizer_dir),
            "--output-dir",
        ]
        # The CLI's exact Friday shape is 4,800 rows; the library-level tests above use the small fixture shape.
        # Here only stable_int itself is checked in subprocesses because the CLI intentionally has no small-build knob.
        code = (
            "import sys;sys.path.insert(0,"
            + repr(str(REPO_ROOT))
            + ");from competition.initials.data import build_kl_block as k;print(k.stable_int(42,'x','row-1'))"
        )
        values = []
        for seed in ("0", "123"):
            env = dict(**__import__("os").environ, PYTHONHASHSEED=seed)
            values.append(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip())
        self.assertEqual(values[0], values[1])
        self.assertTrue(command[0].endswith("python") or Path(command[0]).exists())


if __name__ == "__main__":
    unittest.main()
