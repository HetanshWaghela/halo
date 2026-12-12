"""Scripted authorship-contract tests for the offline AAC application."""

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from competition.initials.aac.controller import AACController, ContractViolation
from competition.initials.aac.decoder import DecodeRequest, StubDecoder
from competition.initials.aac.server import build_controller, make_server
from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.memory import MemoryStore
from competition.initials.evaluation.repair import alpha_runs
from competition.initials.evaluation.text_units import normalize_words

LETTER_INPUTS = ("iwsw", "i h t g t t b", "p c t b o m c", "gmam", "c y t v u a l")


def make_controller(directory: Path, seed: int, profile: str = "default") -> AACController:
    return AACController(StubDecoder(), MemoryStore(directory / f"memory-{seed}.json"), profile=profile)


def generated_result(controller: AACController, request_id: int) -> dict:
    ticket = controller.requests[request_id]
    request = DecodeRequest(
        letters=ticket.letters,
        context=ticket.context,
        memory_entries=ticket.memory_entries,
        draws=32 if ticket.mode == "deep" else 8,
        mode=ticket.mode,
        seed=42 + ticket.id,
        exact_alpha=ticket.exact_alpha,
    )
    return StubDecoder().generate(request)


def build_script(seed: int) -> list[tuple[str, object]]:
    letters = LETTER_INPUTS[seed % len(LETTER_INPUTS)]
    script: list[tuple[str, object]] = [("type", letters), ("partner", f"Context turn {seed % 7}"), ("begin", "fast")]
    if seed % 2:
        script.append(("begin", "deep" if seed % 4 == 1 else "fast"))
    script.append(("complete", "newest"))
    if seed % 3 == 0:
        script.append(("complete", "oldest"))
    script.extend([("select", seed % 3), ("lock", seed % 2)])
    if seed % 4 in {1, 3}:
        script.append(("complete", "oldest"))
    if seed % 5 in {1, 4}:
        script.append(("bad_edit", None))
    if seed % 3 in {1, 2}:
        script.extend([("repair", bool(seed % 2)), ("repair_complete", None)])
    if seed % 4 == 2:
        script.extend([("begin", "fast"), ("interrupt", None), ("complete", "newest")])
    if seed % 6 == 0:
        script.append(("memory", "persistent"))
    if seed % 6 == 3:
        script.append(("memory", "turn"))
    if seed % 5 == 0:
        script.append(("reject", 0))
    if seed % 7 != 4:
        script.append(("speak", None))
    return script


class AACContractSequenceTest(unittest.TestCase):
    def assert_contract_zero(self, controller: AACController, expected_speech: int) -> None:
        snapshot = controller.snapshot()
        contract = snapshot["contract"]
        self.assertEqual(0, contract["unapproved_speech_events"])
        self.assertEqual(0, contract["stale_draft_changes"])
        self.assertEqual(0, contract["locked_word_changes"])
        self.assertEqual(expected_speech, len(snapshot["speech"]["events"]))
        self.assertTrue(
            all(event["approved"] and event["cause"] == "explicit-speak" for event in snapshot["speech"]["events"])
        )
        draft_runs = alpha_runs(snapshot["draft"]["text"])
        for index_text, expected in snapshot["draft"]["locked"].items():
            index = int(index_text)
            self.assertLess(index, len(draft_runs))
            self.assertEqual(expected.casefold(), draft_runs[index].casefold())
        for choice in snapshot["choices"]:
            if choice.get("text"):
                self.assertTrue(
                    letters_match(choice["text"], snapshot["letters"] or choice.get("letters", snapshot["letters"]))
                )

    def test_one_thousand_twenty_four_scripted_sequences_have_zero_contract_violations(self) -> None:
        sequence_count = 1024
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in range(sequence_count):
                controller = make_controller(root, seed)
                requests: list[int] = []
                speak_calls = 0
                selected_text = ""
                selected_version = -1
                script = build_script(seed)
                for action, value in script:
                    if action == "type":
                        controller.type_letters(str(value))
                    elif action == "partner":
                        controller.add_partner_turn(str(value))
                    elif action == "begin":
                        requests.append(controller.begin_request(mode=str(value)))
                    elif action == "complete":
                        if not requests:
                            continue
                        request_id = requests[-1] if value == "newest" else requests[0]
                        before_text = controller.draft_text
                        before_version = controller.draft_version
                        accepted = controller.complete_request(request_id, generated_result(controller, request_id))
                        if not accepted and selected_version >= 0:
                            self.assertEqual(before_text, controller.draft_text)
                            self.assertEqual(before_version, controller.draft_version)
                    elif action == "select":
                        if not controller.choices:
                            continue
                        index = int(value) % len(controller.choices)
                        selected_text = controller.select_choice(index)
                        selected_version = controller.draft_version
                        self.assertEqual(selected_text, controller.draft_text)
                    elif action == "lock":
                        runs = alpha_runs(controller.draft_text)
                        if not runs:
                            continue
                        controller.toggle_lock(int(value) % len(runs))
                    elif action == "bad_edit":
                        if not controller.locked_words:
                            continue
                        before = controller.draft_text
                        with self.assertRaises(ContractViolation):
                            controller.edit_draft("completely different words")
                        self.assertEqual(before, controller.draft_text)
                    elif action == "repair":
                        if not controller.locked_words:
                            continue
                        try:
                            requests.append(controller.begin_repair(deep=bool(value)))
                        except ValueError:
                            continue
                    elif action == "repair_complete":
                        if not requests:
                            continue
                        request_id = requests[-1]
                        ticket = controller.requests[request_id]
                        controller.complete_request(request_id, generated_result(controller, request_id))
                        for choice in controller.choices:
                            text = str(choice["text"])
                            self.assertTrue(letters_match(text, ticket.letters))
                            for index, word in controller.locked_words.items():
                                runs = alpha_runs(text)
                                self.assertLess(index, len(runs))
                                self.assertEqual(word.casefold(), runs[index].casefold())
                            self.assertNotEqual(normalize_words(controller.draft_text), normalize_words(text))
                    elif action == "interrupt":
                        controller.interrupt_pending()
                    elif action == "memory":
                        controller.save_memory("Give me a moment", this_turn_only=value == "turn")
                    elif action == "reject":
                        if controller.choices:
                            controller.reject_choice(int(value) % len(controller.choices))
                    elif action == "speak":
                        if controller.draft_text:
                            controller.speak()
                            speak_calls += 1
                    else:
                        raise AssertionError(f"unknown scripted action {action}")
                    self.assert_contract_zero(controller, speak_calls)
                self.assert_contract_zero(controller, speak_calls)


class AACContractTargetedTest(unittest.TestCase):
    def test_stale_result_cannot_change_selected_draft_or_slate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 1)
            controller.type_letters("iwsw")
            first = controller.begin_request()
            stale_result = generated_result(controller, first)
            second = controller.begin_request()
            controller.execute_request(second)
            choices_before = [row["text"] for row in controller.choices]
            selected = controller.select_choice(0)
            version = controller.draft_version
            self.assertFalse(controller.complete_request(first, stale_result))
            self.assertEqual(selected, controller.draft_text)
            self.assertEqual(version, controller.draft_version)
            self.assertEqual(choices_before, [row["text"] for row in controller.choices])
            self.assertEqual(1, controller.snapshot()["contract"]["stale_results_discarded"])

    def test_locked_word_is_required_in_repair_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 2)
            controller.type_letters("iwsw")
            request_id = controller.begin_request()
            controller.execute_request(request_id)
            draft = controller.select_choice(0)
            locked_index = 1
            controller.toggle_lock(locked_index)
            locked = alpha_runs(draft)[locked_index]
            repair_id = controller.begin_repair()
            ticket = controller.requests[repair_id]
            good = f"I {locked.lower()} some wait"
            bad = {
                "candidates": [
                    {"text": "I sometimes water wait", "seqlogprob": 10.0, "first_draw": 0},
                    {"text": good, "seqlogprob": 9.0, "first_draw": 1},
                ]
            }
            self.assertTrue(controller.complete_request(repair_id, bad))
            self.assertEqual([good], [row["text"] for row in controller.choices])
            self.assertTrue(letters_match(good, ticket.letters))
            runs = alpha_runs(good)
            self.assertEqual(locked.casefold(), runs[locked_index].casefold())

    def test_locking_another_word_makes_a_pending_repair_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 5)
            controller.type_letters("iwsw")
            request_id = controller.begin_request()
            controller.execute_request(request_id)
            controller.select_choice(0)
            controller.toggle_lock(0)
            repair_id = controller.begin_repair()
            result = generated_result(controller, repair_id)
            choices_before = list(controller.choices)
            controller.toggle_lock(1)
            self.assertFalse(controller.complete_request(repair_id, result))
            self.assertEqual(choices_before, controller.choices)
            self.assertEqual(1, controller.snapshot()["contract"]["stale_results_discarded"])

    def test_new_partner_turn_makes_a_pending_result_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 6)
            controller.type_letters("iwsw")
            request_id = controller.begin_request()
            result = generated_result(controller, request_id)
            controller.add_partner_turn("What would you like?")
            self.assertFalse(controller.complete_request(request_id, result))
            self.assertEqual([], controller.choices)
            self.assertEqual(1, controller.snapshot()["contract"]["stale_results_discarded"])

    def test_deleted_memory_invalidates_a_pending_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 3)
            entry = controller.save_memory("Give me a moment")
            controller.type_letters("gmam")
            request_id = controller.begin_request()
            result = generated_result(controller, request_id)
            self.assertTrue(controller.delete_memory(str(entry["id"])))
            self.assertFalse(controller.complete_request(request_id, result))
            self.assertEqual([], controller.choices)
            self.assertEqual(1, controller.snapshot()["contract"]["stale_results_discarded"])

    def test_memory_profiles_and_this_turn_only_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "memory.json"
            first = AACController(StubDecoder(), MemoryStore(path), profile="one")
            second = AACController(StubDecoder(), MemoryStore(path), profile="two")
            saved = first.save_memory("A private phrase")
            self.assertEqual([], second.snapshot()["memory"]["entries"])
            first.save_memory("Turn phrase", this_turn_only=True)
            self.assertEqual(2, len(first.snapshot()["memory"]["entries"]))
            first.type_letters("iwsw")
            request_id = first.begin_request()
            first.execute_request(request_id)
            first.select_choice(0)
            first.speak()
            remaining = first.snapshot()["memory"]["entries"]
            self.assertEqual([str(saved["id"])], [entry["id"] for entry in remaining])
            first.delete_memory(str(saved["id"]))
            self.assertEqual([], first.snapshot()["memory"]["entries"])

    def test_interrupt_makes_late_completion_inert(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = make_controller(Path(temporary), 4)
            controller.type_letters("iwsw")
            request_id = controller.begin_request()
            result = generated_result(controller, request_id)
            self.assertTrue(controller.interrupt_pending())
            self.assertFalse(controller.complete_request(request_id, result))
            self.assertEqual([], controller.choices)
            self.assertEqual("", controller.draft_text)
            self.assertEqual([], controller.snapshot()["speech"]["events"])


class AACServerTest(unittest.TestCase):
    def post_json(self, url: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url + "/api/state", data=None, method="GET")
        del request
        request = urllib.request.Request(
            url + payload.pop("path"), data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_http_round_trip_never_speaks_on_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            controller = build_controller(
                "http://127.0.0.1:8899",
                "gguf",
                Path(temporary) / "memory.json",
                "default",
                stub=True,
            )
            server = make_server("127.0.0.1", 0, controller)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                self.post_json(url, {"path": "/api/letters", "text": "iwsw"})
                response = self.post_json(url, {"path": "/api/expand"})
                self.assertTrue(response["ok"])
                deadline = time.time() + 5
                while time.time() < deadline:
                    state = controller.snapshot()
                    if state["choices"] and state["choices"][0].get("text"):
                        break
                    time.sleep(0.01)
                self.assertTrue(controller.snapshot()["choices"][0]["text"])
                selected = self.post_json(url, {"path": "/api/select", "index": 0})
                self.assertTrue(selected["ok"])
                state = controller.snapshot()
                self.assertEqual([], state["speech"]["events"])
                self.assertEqual(0, state["contract"]["unapproved_speech_events"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_screen_keeps_fixed_choice_nodes_and_explicit_controls(self) -> None:
        root = Path(__file__).parents[1] / "aac" / "static"
        html = (root / "index.html").read_text(encoding="utf-8")
        script = (root / "aac.js").read_text(encoding="utf-8")
        for marker in ('id="speak"', 'id="interrupt"', 'id="repair"', 'id="memory-text"', 'data-slot="2"'):
            self.assertIn(marker, html)
        self.assertEqual(3, html.count('class="choice-row"'))
        self.assertIn("choiceRows", script)
        self.assertNotIn("choices.replaceChildren", script)
        self.assertIn("speechSynthesis", script)
        self.assertIn("/api/speak", script)


if __name__ == "__main__":
    unittest.main()
