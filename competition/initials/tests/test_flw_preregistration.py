"""The frozen First Lost Word pre-registration stays aligned with the launch code."""

from pathlib import Path


def test_flw_preregistration_freezes_arms_checkpoint_gate_and_selection():
    text = Path("competition/initials/preregistration/flw-round28.md").read_text(encoding="utf-8")
    for required in (
        "exactly three arms: `ce`, `matched_random` and `flw`",
        "Step 1,024 is the primary checkpoint",
        "peak learning rate 1.5e-5",
        "no arm uses it",
        "4,074 rows are not sampled",
        "take every row with both an FLW span and an exact-control span first",
        "Stage B runs only if `flw@1024` is at least +1.0",
        "positive paired lower bounds against both `ce` and `matched_random`",
        "09:00 Sunday IST",
        "fallback is to ship the existing tail checkpoint 1,024",
    ):
        assert required in text
