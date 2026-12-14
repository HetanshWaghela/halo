"""Shared waiting for detached Modal function calls."""

import time
from typing import Any

import modal


def wait_for_detached_call(call: Any, label: str, attempts: int = 60, poll_seconds: float = 3600.0) -> Any:
    """Wait for a spawned long job without letting a dropped client connection cancel it.

    `modal run --detach` keeps a spawned call running after the local entrypoint returns, but an
    exception raised locally stops the app and cancels the call (11 Dec: a client-side
    `ConnectionError: Deadline exceeded` cancelled a training job near its end). Only local timeout,
    transport and service errors are retried; a remote failure propagates instead of being mistaken
    for a dropped client connection.
    """
    print(f"{label} function_call_id={call.object_id}", flush=True)
    for attempt in range(1, attempts + 1):
        try:
            return call.get(timeout=poll_seconds)
        except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError, modal.exception.ExecutionError):
            raise
        except TimeoutError:
            print(f"{label} job still running after wait {attempt}", flush=True)
        except (ConnectionError, OSError, modal.exception.ConnectionError, modal.exception.ServiceError) as error:
            print(
                f"{label} local wait {attempt} failed ({type(error).__name__}: {error}); the job keeps running",
                flush=True,
            )
            time.sleep(30)
    print(
        f"{label} result not collected locally; the detached job keeps running; read the summary on the volume",
        flush=True,
    )
    return None
