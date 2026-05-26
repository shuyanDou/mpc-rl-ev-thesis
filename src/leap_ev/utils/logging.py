"""Centralised logging configuration for leap_ev.

All modules should obtain their logger via get_logger(__name__) rather than
calling logging.getLogger() directly, so format and handlers stay consistent.
"""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_configured = False


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted logger.

    Parameters
    ----------
    name : str
        Logger name, typically __name__ of the calling module.

    Returns
    -------
    logging.Logger

    TODO: add file handler + log-level from env var (Phase 1)
    """
    global _configured
    if not _configured:
        logging.basicConfig(format=_FORMAT, datefmt=_DATE_FORMAT, level=logging.INFO)
        _configured = True
    return logging.getLogger(name)
