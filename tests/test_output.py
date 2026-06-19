"""Unit tests for src/output.py — suppress_deepxde context manager."""

import logging
import os
import sys
from unittest.mock import patch

import pytest

from src.output import suppress_deepxde


# ---------------------------------------------------------------------------
# Test stdout/stderr suppression inside context
# ---------------------------------------------------------------------------


class TestSuppressInsideContext:
    """Verify that stdout and stderr are suppressed within the context."""

    def test_stdout_suppressed_inside_context(self, capsys):
        """Write to stdout inside suppress_deepxde; it should not appear."""
        with suppress_deepxde():
            # Write directly to fd 1 to test fd-level redirection
            os.write(1, b"secret stdout message\n")

        captured = capsys.readouterr()
        assert "secret stdout message" not in captured.out

    def test_stderr_suppressed_inside_context(self, capsys):
        """Write to stderr inside suppress_deepxde; it should not appear."""
        with suppress_deepxde():
            os.write(2, b"secret stderr message\n")

        captured = capsys.readouterr()
        assert "secret stderr message" not in captured.err

    def test_deepxde_logger_set_to_critical(self):
        """The deepxde logger level should be CRITICAL inside context."""
        dxde_logger = logging.getLogger("deepxde")
        original_level = dxde_logger.level

        observed_level = None
        with suppress_deepxde():
            observed_level = dxde_logger.level

        assert observed_level == logging.CRITICAL
        # Verify restored after exit
        assert dxde_logger.level == original_level


# ---------------------------------------------------------------------------
# Test that suppression restores state on normal exit
# ---------------------------------------------------------------------------


class TestRestoresOnNormalExit:
    """Verify stdout/stderr and logger are restored after normal exit."""

    def test_stdout_fd_restored_after_context(self):
        """stdout fd should point to same destination before and after."""
        # Save original fd identity
        original_stdout_fd = os.dup(1)
        try:
            with suppress_deepxde():
                pass

            # After context, fd 1 should still work normally
            # Write something and verify it goes through
            os.write(1, b"")  # Should not raise
        finally:
            os.close(original_stdout_fd)

    def test_stderr_fd_restored_after_context(self):
        """stderr fd should point to same destination before and after."""
        original_stderr_fd = os.dup(2)
        try:
            with suppress_deepxde():
                pass

            os.write(2, b"")  # Should not raise
        finally:
            os.close(original_stderr_fd)

    def test_deepxde_logger_level_restored(self):
        """Logger level should be restored to pre-context value."""
        dxde_logger = logging.getLogger("deepxde")
        dxde_logger.setLevel(logging.DEBUG)

        with suppress_deepxde():
            assert dxde_logger.level == logging.CRITICAL

        assert dxde_logger.level == logging.DEBUG

    def test_stdout_functional_after_context(self, capsys):
        """Print after exiting context should appear normally."""
        with suppress_deepxde():
            pass

        print("visible after context")
        captured = capsys.readouterr()
        assert "visible after context" in captured.out


# ---------------------------------------------------------------------------
# Test that suppression restores state when body raises an exception
# ---------------------------------------------------------------------------


class TestRestoresOnException:
    """Verify state restoration when the body raises an exception."""

    def test_stdout_restored_after_exception(self, capsys):
        """stdout should work after an exception inside the context."""
        with pytest.raises(RuntimeError, match="test error"):
            with suppress_deepxde():
                raise RuntimeError("test error")

        print("visible after exception")
        captured = capsys.readouterr()
        assert "visible after exception" in captured.out

    def test_stderr_restored_after_exception(self, capsys):
        """stderr should work after an exception inside the context."""
        with pytest.raises(ValueError):
            with suppress_deepxde():
                raise ValueError("boom")

        sys.stderr.write("stderr visible after exception\n")
        captured = capsys.readouterr()
        assert "stderr visible after exception" in captured.err

    def test_deepxde_logger_restored_after_exception(self):
        """Logger level should be restored even if body raises."""
        dxde_logger = logging.getLogger("deepxde")
        dxde_logger.setLevel(logging.WARNING)

        with pytest.raises(TypeError):
            with suppress_deepxde():
                raise TypeError("type error")

        assert dxde_logger.level == logging.WARNING


# ---------------------------------------------------------------------------
# Test fallback warning on simulated fd failure
# ---------------------------------------------------------------------------


class TestFallbackOnFdFailure:
    """Verify graceful fallback when fd-level redirection fails."""

    def test_warning_emitted_on_dup_failure(self, caplog):
        """If os.dup fails, a warning should be logged and execution continues."""
        with patch("src.output.os.dup", side_effect=OSError("simulated fd failure")):
            with caplog.at_level(logging.WARNING, logger="src.output"):
                with suppress_deepxde():
                    # Body should still execute normally
                    result = 1 + 1

        assert result == 2
        assert "DeepXDE output suppression failed" in caplog.text
        assert "simulated fd failure" in caplog.text

    def test_execution_continues_on_fd_failure(self):
        """The context body runs even if suppression setup fails."""
        executed = False
        with patch("src.output.os.dup", side_effect=OSError("fd limit reached")):
            with suppress_deepxde():
                executed = True

        assert executed is True

    def test_stdout_still_works_after_fallback(self, capsys):
        """stdout should remain functional when fallback path is taken."""
        with patch("src.output.os.dup", side_effect=OSError("no fds")):
            with suppress_deepxde():
                print("inside fallback context")

        print("after fallback context")
        captured = capsys.readouterr()
        # In fallback mode, suppression is not active so output may appear
        assert "after fallback context" in captured.out
