import argparse
import json
import tempfile
import threading
import unittest
from pathlib import Path

import evaluation.mock_server as mock_server
from evaluation._compat import letters_for
from evaluation.baselines.ngram import beam_search, load_model, save_model, train_from_sentences
from evaluation.fresh import build_files
from evaluation.interaction import correction_interaction, static_interaction
from evaluation.jsonl import read_jsonl
from evaluation.mock_server import Handler, serve
from evaluation.prepare import prepare
from evaluation.run import run
from evaluation.scoring import rank_draws
from evaluation.text_units import scan_units, symbols_for_units


class EvaluationTest(unittest.TestCase):
    def test_unit_scan_matches_letter_rule(self) -> None:
        sentences = [
            "I have to go to the bathroom.",
            "can't",
            "I'm ready.",
            "Version 2.5 is out.",
            "No... not now.",
            "email@example.com",
            "well-known fact",
        ]
        for sentence in sentences:
            units = scan_units(sentence, keep_final_punctuation=False)
            self.assertEqual(letters_for(sentence), " ".join(symbols_for_units(units)))

    def test_ranking_votes_then_letter_fit(self) -> None:
        draws = [
            "I have to get to the bathroom.",
            "I have to go to the store.",
            "I have to go to the bathroom.",
            "I have to go to the bathroom.",
            "I have to go to the store.",
        ]
        ranked = rank_draws(draws, "i h t g t t b")
        self.assertEqual("I have to go to the bathroom.", ranked[0]["text"])
        self.assertEqual(2, ranked[0]["votes"])
        self.assertEqual("I have to go to the store.", ranked[1]["text"])

    def test_static_interaction_hit_and_miss_costs(self) -> None:
        target = "I have to go to the bathroom."
        letters = "i h t g t t b"
        hit = static_interaction(target, letters, [{"text": target}])
        self.assertEqual(9, hit["actions"])
        miss = static_interaction(target, letters, [])
        self.assertGreater(miss["actions"], hit["actions"])
        self.assertEqual(0, miss["suggestions_read"])

    def test_correction_interaction_charges_initial_screen_correction_and_fallback(self) -> None:
        target = "I need coffee."
        letters = "i n c"
        hit = correction_interaction(target, letters, {"success": True, "charged_actions": 2, "searches": 1})
        self.assertEqual(6, hit["actions"])
        self.assertEqual(2, hit["requests"])
        miss = correction_interaction(
            target,
            letters,
            {"success": False, "charged_actions": 2, "searches": 1, "final": {"best": "I need tea."}},
        )
        self.assertGreater(miss["actions"], hit["actions"])
        self.assertGreater(miss["completion_keys"], 0)

    def test_interaction_counts_multi_character_digit_slots_as_key_presses(self) -> None:
        target = "Room 22 is ready."
        letters = "r 22 i r"
        hit = static_interaction(target, letters, [{"text": target}])
        self.assertEqual(5, hit["letter_keys"])

    def test_trigram_beam_and_deterministic_save(self) -> None:
        model = train_from_sentences(
            [
                "I have to go to the bathroom.",
                "I have to go to the store.",
                "Can I have some water?",
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.gz"
            second = Path(directory) / "second.gz"
            save_model(model, first)
            save_model(model, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            loaded = load_model(first)
        ranked = beam_search(loaded, "i h t g t t b", beam_width=8, max_candidates=3)
        self.assertEqual("i have to go to the bathroom.", ranked[0]["text"])

    def test_fresh_separates_input_and_answer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "new.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "id": "x",
                        "history": [["A", "What should I bring?"]],
                        "sentence": "I have to go to the bathroom.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "out"
            build_files(source, output, 24)
            model_rows = read_jsonl(output / "model-input.jsonl")
            answer_rows = read_jsonl(output / "hidden-answers.jsonl")
            self.assertEqual(1, len(model_rows))
            self.assertNotIn("bathroom", json.dumps(model_rows))
            self.assertEqual("I have to go to the bathroom.", answer_rows[0]["answer"])

    def test_prepare_refuses_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {
                "id": "x",
                "messages": [{"role": "user", "content": "Letters: x"}, {"role": "assistant", "content": "x"}],
                "meta": {"letters": "x"},
            }
            data = root / "rows.jsonl"
            data.write_text(json.dumps(row) + "\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({"splits": {"bad": {"path": "rows.jsonl", "sha256": "0" * 64}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                prepare(manifest, root / "cache")

    def test_mock_server_end_to_end(self) -> None:
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prompt = "Conversation so far: (none)\n\nLetters: i h t g t t b"
                row = {
                    "id": "x",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "I have to go to the bathroom."},
                    ],
                    "meta": {"letters": "i h t g t t b", "group": "g", "wording": "new", "noise": "clean"},
                }
                items = root / "items.jsonl"
                items.write_text(json.dumps(row) + "\n", encoding="utf-8")
                args = argparse.Namespace(
                    input_file=items,
                    input_sha256=None,
                    answers=None,
                    cache=None,
                    split="test",
                    max_items=None,
                    output_dir=root / "out",
                    endpoint=f"http://127.0.0.1:{port}",
                    model="mock",
                    base_model=None,
                    server_command=None,
                    seed=42,
                    batch_size=1,
                    workers=1,
                    timeout=10.0,
                    wording=None,
                    decode="free",
                )
                summary = run(args)
                self.assertEqual(1.0, summary["scores"]["all"]["exact_words@1"]["rate"])
                self.assertTrue((root / "out" / "per-item.jsonl").is_file())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            with Handler.state.lock:
                Handler.state.requests.clear()

    def test_fresh_panels_abort_before_generation_on_exact_or_near_training_overlap(self) -> None:
        cases = [
            ("exact", "alpha beta gamma delta", "alpha beta gamma delta", "train.jsonl"),
            ("near", "beta alpha gamma delta", "alpha beta gamma delta", "general-sd.jsonl"),
            ("tail-only", "alpha beta gamma delta", "alpha beta gamma delta", "tail.jsonl"),
        ]
        for label, target, training_target, overlap_name in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                input_path = root / "input.jsonl"
                answers_path = root / "answers.jsonl"
                letters = "a b g d"
                input_row = {
                    "id": "fresh-row",
                    "messages": [{"role": "user", "content": f"Conversation so far: (none)\n\nLetters: {letters}"}],
                    "meta": {"letters": letters, "wording": "unknown", "near_duplicate": False},
                }

                def training_row(text: str, letters: str = letters) -> dict:
                    return {
                        "messages": [
                            {"role": "user", "content": "unrelated training context"},
                            {"role": "assistant", "content": text},
                        ],
                        "meta": {"letters": letters},
                    }

                training_texts = {
                    "train.jsonl": "completely different parent sentence",
                    "general-sd.jsonl": "another unrelated replay sentence",
                    "tail.jsonl": "a third unrelated tail sentence",
                }
                training_texts[overlap_name] = training_target
                training_paths = []
                for name, text in training_texts.items():
                    path = root / name
                    path.write_text(json.dumps(training_row(text)) + "\n", encoding="utf-8")
                    training_paths.append(path)
                input_path.write_text(json.dumps(input_row) + "\n", encoding="utf-8")
                answers_path.write_text(json.dumps({"id": "fresh-row", "answer": target}) + "\n", encoding="utf-8")
                args = argparse.Namespace(
                    input_file=input_path,
                    input_sha256=None,
                    answers=answers_path,
                    answers_sha256=None,
                    cache=None,
                    split="fresh-main",
                    max_items=None,
                    output_dir=root / "out",
                    endpoint="http://127.0.0.1:9",
                    model="mock",
                    base_model=None,
                    server_command=None,
                    seed=42,
                    batch_size=1,
                    workers=1,
                    timeout=1.0,
                    wording=None,
                    decode="free",
                    training_file=training_paths,
                    training_recipe="synthetic",
                    data_version="test",
                    processed_manifest_sha256="",
                )
                with self.assertRaisesRegex(ValueError, "contaminated before generation"):
                    run(args)
                self.assertFalse((root / "out").exists())

    def test_fresh_panels_require_training_files_for_the_freshness_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            answers_path = root / "answers.jsonl"
            letters = "a b g d"
            input_path.write_text(
                json.dumps(
                    {
                        "id": "fresh-row",
                        "messages": [{"role": "user", "content": f"Conversation so far: (none)\n\nLetters: {letters}"}],
                        "meta": {"letters": letters},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            answers_path.write_text(json.dumps({"id": "fresh-row", "answer": "alpha beta gamma delta"}) + "\n", encoding="utf-8")
            args = argparse.Namespace(
                input_file=input_path,
                input_sha256=None,
                answers=answers_path,
                answers_sha256=None,
                cache=None,
                split="fresh-main",
                max_items=None,
                output_dir=root / "out",
                endpoint="http://127.0.0.1:9",
                model="mock",
                base_model=None,
                server_command=None,
                seed=42,
                batch_size=1,
                workers=1,
                timeout=1.0,
                wording=None,
                decode="free",
                training_file=[],
                training_recipe="synthetic",
                data_version="test",
                processed_manifest_sha256="",
            )
            with self.assertRaisesRegex(ValueError, "requires training files"):
                run(args)

    def test_filter_fallback_is_suppressed_at_display_boundary(self) -> None:
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        original = mock_server._FIXTURES.get("q q")
        mock_server._FIXTURES["q q"] = ["Zoo zoom."] * 8
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prompt = "Conversation so far: (none)\n\nLetters: q q"
                row = {
                    "id": "x",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "Quick quiet."},
                    ],
                    "meta": {"letters": "q q", "group": "g", "wording": "new", "noise": "clean"},
                }
                items = root / "items.jsonl"
                items.write_text(json.dumps(row) + "\n", encoding="utf-8")
                args = argparse.Namespace(
                    input_file=items,
                    input_sha256=None,
                    answers=None,
                    cache=None,
                    split="test",
                    max_items=None,
                    output_dir=root / "out",
                    endpoint=f"http://127.0.0.1:{port}",
                    model="mock",
                    base_model=None,
                    server_command=None,
                    seed=42,
                    batch_size=1,
                    workers=1,
                    timeout=10.0,
                    wording=None,
                    decode="filter",
                )
                summary = run(args)
                self.assertEqual(1, summary["decode"]["filter_fallbacks"])
                self.assertEqual(1, summary["decode"]["display_suppressed_candidates"])
                item = read_jsonl(root / "out" / "per-item.jsonl")[0]
                self.assertEqual([], item["ranked"])
                self.assertEqual(0.0, summary["scores"]["all"]["exact_words@1"]["rate"])
        finally:
            if original is None:
                mock_server._FIXTURES.pop("q q", None)
            else:
                mock_server._FIXTURES["q q"] = original
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            with Handler.state.lock:
                Handler.state.requests.clear()

    def test_decode_modes_with_mock_server(self) -> None:
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            for decode in ("free", "filter", "regex"):
                with self.subTest(decode=decode), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    prompt = "Conversation so far: (none)\n\nLetters: i h t g t t b"
                    row = {
                        "id": "x",
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": "I have to go to the bathroom."},
                        ],
                        "meta": {"letters": "i h t g t t b", "group": "g", "wording": "new", "noise": "clean"},
                    }
                    items = root / "items.jsonl"
                    items.write_text(json.dumps(row) + "\n", encoding="utf-8")
                    args = argparse.Namespace(
                        input_file=items,
                        input_sha256=None,
                        answers=None,
                        cache=None,
                        split="test",
                        max_items=None,
                        wording=None,
                        decode=decode,
                        output_dir=root / "out",
                        endpoint=f"http://127.0.0.1:{port}",
                        model="mock",
                        base_model=None,
                        server_command=None,
                        seed=42,
                        batch_size=1,
                        workers=1,
                        timeout=10.0,
                    )
                    with Handler.state.lock:
                        Handler.state.requests.clear()
                    summary = run(args)
                    self.assertEqual(decode, summary["decode"]["mode"])
                    self.assertEqual(8, summary["decode"]["draws"])
                    self.assertEqual(0, summary["decode"]["filter_fallbacks"])
                    if decode != "regex":
                        self.assertEqual(1.0, summary["scores"]["all"]["exact_words@1"]["rate"])
                    with Handler.state.lock:
                        payload = dict(Handler.state.requests[0])
                    if decode == "regex":
                        self.assertIn("regex", payload.get("structured_outputs", {}))
                        self.assertEqual(0, summary["decode"]["letter_mismatches"])
                        item = read_jsonl(root / "out" / "per-item.jsonl")[0]
                        self.assertIn("regex_sha256", item["decode"])
                    else:
                        self.assertNotIn("structured_outputs", payload)
                        self.assertEqual(2, summary["decode"]["letter_mismatches"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            with Handler.state.lock:
                Handler.state.requests.clear()


if __name__ == "__main__":
    unittest.main()
