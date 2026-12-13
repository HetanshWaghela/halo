"""Shared hard-deadline helpers for evaluation jobs and their HTTP calls."""

import time


class EvaluationDeadlineExceeded(RuntimeError):
    """The job-level evaluation deadline fired."""


def reject_evaluation_deadline_passed(deadline: float | None, phase: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise EvaluationDeadlineExceeded(f"evaluation hard time cap fired before {phase}")


def timeout_before_deadline(timeout: float, deadline: float | None) -> float:
    if deadline is None:
        return timeout
    return max(0.001, min(float(timeout), deadline - time.monotonic()))
