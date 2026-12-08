import io
import unittest
from contextlib import redirect_stdout

from competition.initials.scripts.preflight_gpu import reject_render_mismatch, thinking_payload_off


class PreflightChecksTest(unittest.TestCase):
    def test_render_mismatch_warning_fails(self):
        warning = "The chat template's generation prompt opens a reply with x, but a reply it renders for training opens with y"
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            reject_render_mismatch(warning)
        reject_render_mismatch("ordinary training output")

    def test_thinking_payload_detection(self):
        self.assertTrue(thinking_payload_off('"chat_template_kwargs": {"enable_thinking": False}'))
        self.assertFalse(thinking_payload_off('"chat_template_kwargs": {"enable_thinking": True}'))
        self.assertFalse(thinking_payload_off('{"temperature": 0}'))


if __name__ == "__main__":
    unittest.main()
