import time
import unittest
from unittest import mock

from competition.initials.evaluation.deadline import EvaluationDeadlineExceeded
from competition.initials.scripts.score_authorship import score_authorship_row


def scoring_row():
    return {
        "id": "row",
        "pair": "pair",
        "side": "left",
        "condition": "own",
        "letters": "s w c g",
        "history": [],
        "target": "surely we can go",
        "counterpart_target": "speak with care going",
    }


class ScoreAuthorshipTest(unittest.TestCase):
    def test_row_scoring_stops_before_the_server_when_the_deadline_has_passed(self):
        client = mock.Mock()
        with self.assertRaisesRegex(EvaluationDeadlineExceeded, "teacher-forced"):
            score_authorship_row(scoring_row(), client, "model", "plain", [], 42, deadline=time.monotonic() - 0.01)
        client.chat_completion.assert_not_called()

    def test_row_scoring_shrinks_the_completions_timeout_to_the_deadline(self):
        client = mock.Mock()
        client.base_url = "http://127.0.0.1:8123"
        client.timeout = 300.0
        deadline = time.monotonic() + 1.0
        with (
            mock.patch(
                "competition.initials.scripts.score_authorship.rendered_prompt",
                return_value=("prompt", [1], {"total_tokens": 1}),
            ),
            mock.patch("competition.initials.scripts.score_authorship.score_candidates") as score,
        ):
            def fake_score(*args, **kwargs):
                for candidate in args[4]:
                    candidate["seqlogprob"] = -1.0
                    candidate["tokens"] = 1
                return {"requests": 1}

            score.side_effect = fake_score
            score_authorship_row(scoring_row(), client, "model", "plain", [], 42, deadline=deadline)
        self.assertLessEqual(float(score.call_args.args[5]), 1.0)


if __name__ == "__main__":
    unittest.main()
