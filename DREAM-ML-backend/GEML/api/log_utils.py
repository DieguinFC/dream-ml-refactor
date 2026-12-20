"""Helpers for writing request values to the logs."""

import unicodedata


def log_value(value) -> str:
    """Return ``value`` as text without control characters or line separators,
    so one log call stays on one line.

    Use it for values that come from a request and that the code does not already
    validate. Everything else in the message is left as it is.
    """
    return "".join(
        char
        for char in str(value)
        if unicodedata.category(char) not in ("Cc", "Zl", "Zp")
    )
