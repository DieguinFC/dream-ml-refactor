"""Validation of the folder paths that clients send to the API."""

import logging
import os
import re
import unicodedata

from django.conf import settings

logger = logging.getLogger(__name__)


class ExperimentPathError(ValueError):
    """The requested folder is not allowed."""


class ExperimentNotFoundError(ExperimentPathError):
    """The folder is inside EXPERIMENTS_DIR but does not exist."""


def _has_control(text) -> bool:
    return any(unicodedata.category(char) == "Cc" for char in text)


def resolve_experiment_dir(raw_path, allow_base=False) -> str:
    """Return the real path of ``raw_path`` if it is an existing folder inside
    EXPERIMENTS_DIR.

    Symlinks and ``..`` are resolved before the check. Pass ``allow_base`` to
    also accept EXPERIMENTS_DIR itself. The error messages never include the
    requested path, so they are safe to log. A path with control characters, such as a
    line break, is refused.
    """
    if not isinstance(raw_path, str) or not raw_path or _has_control(raw_path):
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
    # Already refused above if it had a line break; this marks the value as safe to log.
    return path.replace("\r", "").replace("\n", "")


class InvalidFileNameError(ValueError):
    """The name of an uploaded file is not allowed."""


def upload_file_name(raw_name) -> str:
    """Return the file name of an upload, without any folder part.

    The name ends up in arguments of ``dvc`` and ``git``, so a name that is empty, is
    ``.`` or ``..``, starts with ``-`` or has control characters is refused. Spaces,
    accents and other printable characters are fine. The error never includes the name.
    The checks run on the last part of the name, whichever separator it has.
    """
    last = re.split(r"[\\/]", raw_name)[-1] if isinstance(raw_name, str) else ""
    if not last or last in (".", "..") or last.startswith("-") or _has_control(last):
        raise InvalidFileNameError("El nombre del archivo no es válido")
    # Line breaks were refused above; removing them again marks the value as safe to log.
    return os.path.basename(raw_name).replace("\r", "").replace("\n", "")


def resolve_replay_source(pipeline_config):
    """Return ``(source_dir, raw_rel_path)`` for the replay of ``pipeline_config``.

    ``source_dir`` is the experiment named by ``experiment_name``, which must be a
    direct child of EXPERIMENTS_DIR. It does not have to exist: ``dvc get`` reports
    that. ``raw_rel_path`` is the raw file of the first step, which must stay inside
    ``source_dir``. The error messages never include the requested values.
    """
    name = pipeline_config.get("experiment_name")
    if not isinstance(name, str) or not name or "\0" in name:
        raise ExperimentPathError("El pipeline_config no tiene un experiment_name válido")
    base = os.path.realpath(settings.EXPERIMENTS_DIR)
    source_dir = os.path.realpath(os.path.join(base, name))
    # A single folder name: "..", "a/b", an absolute path or a symlink out all fail here.
    if os.path.dirname(source_dir) != base:
        raise ExperimentPathError("El experiment_name está fuera de EXPERIMENTS_DIR")

    raw_rel_path = pipeline_config["steps"][0]["outputs"]["raw_data"]["path"]
    if not isinstance(raw_rel_path, str) or not raw_rel_path or "\0" in raw_rel_path:
        raise ExperimentPathError("La ruta del archivo raw es inválida")
    normalized = os.path.normpath(raw_rel_path)
    escapes = normalized == ".." or normalized.startswith(("../", "..\\"))
    has_drive = bool(os.path.splitdrive(normalized)[0])  # "C:x" is not absolute on Windows
    if os.path.isabs(normalized) or normalized.startswith(("/", "\\")) or escapes or has_drive:
        raise ExperimentPathError("La ruta del archivo raw debe ser relativa al experimento")
    return source_dir, raw_rel_path


def try_resolve_experiment_dir(raw_path, allow_base=False):
    """Like ``resolve_experiment_dir``, but return ``(path, None)`` or ``(None, refusal)``.

    ``refusal`` is ``"missing"`` for a folder that is inside EXPERIMENTS_DIR but does not
    exist, and ``"refused"`` for anything else. The reason is logged without the path.
    """
    try:
        return resolve_experiment_dir(raw_path, allow_base=allow_base), None
    except ExperimentNotFoundError as e:
        logger.warning("Rejected experiment folder: %s", e)
        return None, "missing"
    except ExperimentPathError as e:
        logger.warning("Rejected experiment folder: %s", e)
        return None, "refused"
