"""Validation of the folder paths that clients send to the API."""

import os

from django.conf import settings


class ExperimentPathError(ValueError):
    """The requested folder is not allowed."""


class ExperimentNotFoundError(ExperimentPathError):
    """The folder is inside EXPERIMENTS_DIR but does not exist."""


def resolve_experiment_dir(raw_path, allow_base=False) -> str:
    """Return the real path of ``raw_path`` if it is an existing folder inside
    EXPERIMENTS_DIR.

    Symlinks and ``..`` are resolved before the check. Pass ``allow_base`` to
    also accept EXPERIMENTS_DIR itself. The error messages never include the
    requested path, so they are safe to log.
    """
    if not isinstance(raw_path, str) or not raw_path or "\0" in raw_path:
        raise ExperimentPathError("Ruta de experimento vacía o inválida")

    base = os.path.realpath(settings.EXPERIMENTS_DIR)
    path = os.path.realpath(raw_path)

    is_base = allow_base and path == base
    # The trailing separator keeps a sibling such as "<base>-2" outside.
    if not is_base and not path.startswith(os.path.join(base, "")):
        raise ExperimentPathError("La ruta está fuera de EXPERIMENTS_DIR")
    # Checked after the containment test, so nothing reveals what exists outside.
    if not os.path.isdir(path):
        raise ExperimentNotFoundError("La carpeta del experimento no existe")
    return path
