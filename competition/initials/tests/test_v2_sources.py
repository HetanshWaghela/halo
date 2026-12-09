import csv
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from competition.initials.data.v2_sources import iter_blended_skill_talk, iter_multidogo, iter_sgd


class V2SourcesTest(unittest.TestCase):
    def test_sgd_reader_preserves_both_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sgd.zip"
            payload = [
                {
                    "dialogue_id": "d1",
                    "services": ["Calendar_1"],
                    "turns": [
                        {"speaker": "USER", "utterance": "Check my calendar."},
                        {"speaker": "SYSTEM", "utterance": "For which day?"},
                    ],
                }
            ]
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("x/train/dialogues_001.json", json.dumps(payload))
            rows = list(iter_sgd(path, "CC-BY-SA-4.0"))
            self.assertEqual(rows[0].turns, (("writer", "Check my calendar."), ("other", "For which day?")))

    def test_multidogo_joins_full_context_by_conversation_and_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multidogo.zip"
            uuid = "009ab879-ab52-4507-979e-8bc92badecef"
            annotated = io.StringIO()
            writer = csv.DictWriter(
                annotated,
                fieldnames=["conversationId", "turnNumber", "utteranceId", "utterance", "slot-labels", "intent"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerow(
                {
                    "conversationId": uuid,
                    "turnNumber": "2",
                    "utteranceId": "x",
                    "utterance": "i want a flight",
                    "slot-labels": "O",
                    "intent": "bookflight",
                }
            )
            full = "\n".join(
                [
                    "conversationId,turnNumber,utteranceId,utterance,authorRole",
                    f"acs-{uuid}-1,0,u0,Welcome,customer",
                    f"acs-{uuid}-1,1,u1,How can I help?,agent",
                    f"acs-{uuid}-1,2,u2,I want a flight,customer",
                ]
            )
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(
                    "x/data/paper_splits/splits_annotated_at_turn_level/airline/train.tsv", annotated.getvalue()
                )
                archive.writestr("x/data/unannotated/airline.tsv", full)
            rows = list(iter_multidogo(path, "CDLA-Permissive-1.0"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].turns[1], ("other", "How can I help?"))
            self.assertEqual(rows[0].turns[2], ("writer", "I want a flight"))

    def test_blended_skill_talk_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bst.tgz"
            payload = json.dumps([{"context_dataset": "x", "dialog": [[0, "hello"], [1, "hi there"]]}]).encode()
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("train.json")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            rows = list(iter_blended_skill_talk(path, "CC-BY-4.0"))
            self.assertEqual(rows[0].turns, (("writer", "hello"), ("other", "hi there")))


if __name__ == "__main__":
    unittest.main()
