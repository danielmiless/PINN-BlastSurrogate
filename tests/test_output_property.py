"""Property-based tests for the output suppression module (src/output.py).

Feature: repo-polish-and-colab, Property 1: Output suppression round-trip restores I/O state
"""

import logging
import os

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.output import suppress_deepxde


# Strategy for valid Python logging levels
log_levels = st.sampled_from(
    [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL, logging.NOTSET]
)


# Feature: repo-polish-and-colab, Property 1: Output suppression round-trip restores I/O state
@pytest.mark.property
@settings(max_examples=25)
@given(
    initial_level=log_levels,
    should_raise=st.booleans(),
)
def test_suppress_deepxde_restores_io_state(
    initial_level: int, should_raise: bool
) -> None:
    """Property 1: Output suppression round-trip restores I/O state.

    For any initial state of stdout and stderr file descriptors, entering and
    exiting the suppress_deepxde context manager (whether the body succeeds or
    raises) SHALL leave stdout and stderr pointing to the same file descriptors
    as before entry, and the deepxde logger level SHALL be restored to its
    original value.

    **Validates: Requirements 1.1, 1.2, 1.3**
    """
    dxde_logger = logging.getLogger("deepxde")

    # Set the initial logger level to a random valid level
    dxde_logger.setLevel(initial_level)

    # Capture pre-entry fd state by reading what fd 1 and 2 point to
    # We use os.fstat to get the inode/device of the current stdout/stderr
    pre_stdout_stat = os.fstat(1)
    pre_stderr_stat = os.fstat(2)

    if should_raise:
        # Exercise exception path
        with pytest.raises(RuntimeError):
            with suppress_deepxde():
                raise RuntimeError("simulated failure inside context")
    else:
        # Exercise normal path
        with suppress_deepxde():
            pass

    # After exiting, verify fd restoration
    post_stdout_stat = os.fstat(1)
    post_stderr_stat = os.fstat(2)

    # File descriptors should point to the same underlying file (same inode/device)
    assert pre_stdout_stat.st_dev == post_stdout_stat.st_dev, (
        f"stdout device changed: {pre_stdout_stat.st_dev} -> {post_stdout_stat.st_dev}"
    )
    assert pre_stdout_stat.st_ino == post_stdout_stat.st_ino, (
        f"stdout inode changed: {pre_stdout_stat.st_ino} -> {post_stdout_stat.st_ino}"
    )
    assert pre_stderr_stat.st_dev == post_stderr_stat.st_dev, (
        f"stderr device changed: {pre_stderr_stat.st_dev} -> {post_stderr_stat.st_dev}"
    )
    assert pre_stderr_stat.st_ino == post_stderr_stat.st_ino, (
        f"stderr inode changed: {pre_stderr_stat.st_ino} -> {post_stderr_stat.st_ino}"
    )

    # Logger level should be restored to original value
    assert dxde_logger.level == initial_level, (
        f"deepxde logger level not restored: expected {initial_level}, "
        f"got {dxde_logger.level}"
    )
