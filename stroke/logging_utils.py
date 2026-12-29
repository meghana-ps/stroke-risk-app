"""Project-wide logging setup.

All module loggers are children of the "stroke" logger (e.g. "stroke.cleaning"),
so configuring "stroke" once (console + optional file) captures every message
from the package in one place.
"""
import logging
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_BASE = "stroke"


def get_logger(name: str = _BASE, log_file: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    """Return a logger under the 'stroke' hierarchy. Safe to call repeatedly."""
    base = logging.getLogger(_BASE)
    if not base.handlers:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter(_FORMAT))
        base.addHandler(sh)
        base.setLevel(level)
        base.propagate = False
    if log_file is not None:
        log_file = Path(log_file).resolve()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file
                   for h in base.handlers):
            fh = logging.FileHandler(log_file)
            fh.setFormatter(logging.Formatter(_FORMAT))
            base.addHandler(fh)
    return logging.getLogger(name if name.startswith(_BASE) else f"{_BASE}.{name}")
