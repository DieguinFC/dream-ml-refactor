"""Helpers for writing request values to the logs."""


def log_value(value) -> str:
    """Return ``value`` as text without line breaks, so one log call stays on one line.

    Use it for values that come from a request and that the code does not already
    validate. Everything else in the message is left as it is.
    """
    return str(value).replace("\r", "").replace("\n", "")
