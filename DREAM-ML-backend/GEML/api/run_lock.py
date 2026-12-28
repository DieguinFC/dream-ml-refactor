"""One MLflow step at a time.

MLflow keeps its active run in a list shared by the whole process, while Django serves
each request in its own thread. A step that starts while another one is running fails with
"Run with UUID ... is already active", and training used to end the run of the other step.
"""

import contextlib
import functools
import logging
import threading

logger = logging.getLogger(__name__)

# Long enough for a short step to finish. Behind a training, the request gets an answer
# instead of hanging until the training ends.
WAIT_SECONDS = 120

# Reentrant, because the training view and the service it calls both take it.
_run_lock = threading.RLock()


class StepInProgressError(RuntimeError):
    """Another step kept MLflow busy for longer than WAIT_SECONDS."""


@contextlib.contextmanager
def mlflow_step():
    """Hold the turn for one step, waiting up to WAIT_SECONDS for the running one."""
    if not _run_lock.acquire(timeout=WAIT_SECONDS):
        raise StepInProgressError("Hay otro paso en ejecución. Espera a que termine e inténtalo de nuevo.")
    try:
        yield
    finally:
        _run_lock.release()


def one_mlflow_step_at_a_time(step):
    """Run ``step`` inside ``mlflow_step``."""

    @functools.wraps(step)
    def wrapper(*args, **kwargs):
        with mlflow_step():
            return step(*args, **kwargs)

    return wrapper


def run_training(train, mlflow, **kwargs):
    """Call ``train`` with no active run before or after it, and return its result.

    An active run is only ended while holding the turn: otherwise it belongs to another
    step. ``mlflow`` is the module as the calling view sees it.
    """
    with mlflow_step():
        if mlflow.active_run():
            mlflow.end_run()
            logger.warning("Run MLflow activa detectada y finalizada")
        try:
            return train(**kwargs)
        finally:
            if mlflow.active_run():
                mlflow.end_run()
