"""One MLflow step at a time.

MLflow keeps its active run in a list shared by the whole process, while Django serves
each request in its own thread. A step that starts while another one is running fails with
"Run with UUID ... is already active", and training used to end the run of the other step.
"""

import functools
import threading

# Reentrant, because the training view and the service it calls both take it.
_run_lock = threading.RLock()


def one_mlflow_step_at_a_time(step):
    """Make ``step`` wait until no other decorated step is running."""

    @functools.wraps(step)
    def wrapper(*args, **kwargs):
        with _run_lock:
            return step(*args, **kwargs)

    return wrapper
