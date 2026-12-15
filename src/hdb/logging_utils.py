"""Shared logging setup: console output plus a log file in logs/."""

from __future__ import annotations

import logging
from pathlib import Path

from hdb.config import LOGS_DIR

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO, log_file: Path | None = None) -> None:
    """Configure the root logger once. Safe to call more than once."""
    root = logging.getLogger()
    if getattr(root, "_hdb_configured", False):
        return
    root.setLevel(level)
    formatter = logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    log_file = log_file or LOGS_DIR / "pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Keep third-party libraries quiet unless something goes wrong.
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    root._hdb_configured = True  # type: ignore[attr-defined]
