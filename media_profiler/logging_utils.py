"""Logging helpers used by the CLI and scripts."""

from __future__ import annotations

import logging
import sys


def setup_logging(verbose: bool = False) -> None:
    """Configure concise console logging.

    The function is idempotent enough for tests and repeated CLI calls: existing
    handlers are replaced so messages do not get duplicated.
    """

    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)

