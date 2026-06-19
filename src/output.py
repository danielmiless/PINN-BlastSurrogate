"""Output suppression utilities for DeepXDE verbose logging.

Provides context managers that silence DeepXDE's compilation messages,
backend initialization output, and per-iteration training logs by
redirecting file descriptors and adjusting logger levels.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)


@contextmanager
def suppress_deepxde() -> Generator[None, None, None]:
    """Suppress DeepXDE compilation and training output.

    Mechanism:
    1. Redirect stdout/stderr file descriptors to os.devnull
    2. Set 'deepxde' logger level to CRITICAL
    3. On exit, restore original file descriptors and logger level

    Falls back gracefully if suppression setup fails — emits a warning
    via the Python logging system and yields without suppression.
    """
    dxde_logger = logging.getLogger("deepxde")
    original_log_level = dxde_logger.level

    # Attempt fd-level suppression setup
    try:
        original_stdout_fd = os.dup(1)
        original_stderr_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception as e:
        logger.warning(
            "DeepXDE output suppression failed: %s. Falling back to default.", e
        )
        yield
        return

    # Suppress deepxde logger
    dxde_logger.setLevel(logging.CRITICAL)

    try:
        yield
    finally:
        # Restore file descriptors
        os.dup2(original_stdout_fd, 1)
        os.dup2(original_stderr_fd, 2)
        os.close(original_stdout_fd)
        os.close(original_stderr_fd)

        # Restore logging level
        dxde_logger.setLevel(original_log_level)
