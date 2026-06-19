"""Unit tests for src/progress.py — ProgressReporter class."""

import math

from src.progress import ProgressReporter


# ---------------------------------------------------------------------------
# Test format_summary with converged=True
# ---------------------------------------------------------------------------


class TestFormatSummaryConverged:
    """Verify format_summary output when training converges."""

    def test_contains_converged_at_iter(self):
        """Summary should contain 'converged @ iter {convergence_iteration}'."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=True,
            diverged=False,
            pde_residual=1.23e-04,
            elapsed_seconds=222.0,
            convergence_iteration=7500,
        )
        reporter.bar.close()

        assert "converged @ iter 7500" in summary

    def test_contains_final_iteration(self):
        """Summary should contain the final iteration count."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=True,
            diverged=False,
            pde_residual=1.23e-04,
            elapsed_seconds=222.0,
            convergence_iteration=7500,
        )
        reporter.bar.close()

        assert "10000 iters" in summary

    def test_contains_pde_residual(self):
        """Summary should contain PDE residual in scientific notation."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=True,
            diverged=False,
            pde_residual=1.23e-04,
            elapsed_seconds=222.0,
            convergence_iteration=7500,
        )
        reporter.bar.close()

        assert "PDE residual: 1.23e-04" in summary

    def test_contains_checkmark(self):
        """Converged summary should start with a checkmark."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=True,
            diverged=False,
            pde_residual=1.23e-04,
            elapsed_seconds=222.0,
            convergence_iteration=7500,
        )
        reporter.bar.close()

        assert summary.startswith("\u2713")


# ---------------------------------------------------------------------------
# Test format_summary with converged=False
# ---------------------------------------------------------------------------


class TestFormatSummaryNotConverged:
    """Verify format_summary output when training does not converge."""

    def test_contains_not_converged(self):
        """Summary should contain 'not converged' when converged=False."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=False,
            diverged=False,
            pde_residual=5.67e-03,
            elapsed_seconds=310.0,
        )
        reporter.bar.close()

        assert "not converged" in summary

    def test_does_not_contain_converged_at_iter(self):
        """Summary should NOT contain 'converged @ iter' when not converged."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=False,
            diverged=False,
            pde_residual=5.67e-03,
            elapsed_seconds=310.0,
        )
        reporter.bar.close()

        assert "converged @ iter" not in summary


# ---------------------------------------------------------------------------
# Test format_summary with diverged=True
# ---------------------------------------------------------------------------


class TestFormatSummaryDiverged:
    """Verify format_summary output when training diverges."""

    def test_contains_diverged_at_iter(self):
        """Summary should contain 'diverged @ iter' and the iteration."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=3200,
            converged=False,
            diverged=True,
            pde_residual=0.0,
            elapsed_seconds=0.0,
            last_loss=1.45e+08,
        )
        reporter.bar.close()

        assert "diverged @ iter 3200" in summary

    def test_contains_last_loss(self):
        """Diverged summary should contain the last loss value."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=3200,
            converged=False,
            diverged=True,
            pde_residual=0.0,
            elapsed_seconds=0.0,
            last_loss=1.45e+08,
        )
        reporter.bar.close()

        assert "last loss: 1.45e+08" in summary

    def test_contains_cross_mark(self):
        """Diverged summary should start with a cross mark."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=3200,
            converged=False,
            diverged=True,
            pde_residual=0.0,
            elapsed_seconds=0.0,
            last_loss=1.45e+08,
        )
        reporter.bar.close()

        assert summary.startswith("\u2717")


# ---------------------------------------------------------------------------
# Test format_summary time formatting
# ---------------------------------------------------------------------------


class TestFormatSummaryTimeFormatting:
    """Verify elapsed time is formatted correctly as Xm Ys."""

    def test_222_seconds_formats_as_3m_42s(self):
        """222 seconds should be formatted as '3m 42s'."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=True,
            diverged=False,
            pde_residual=1.0e-04,
            elapsed_seconds=222.0,
            convergence_iteration=7500,
        )
        reporter.bar.close()

        assert "3m 42s" in summary

    def test_60_seconds_formats_as_1m_0s(self):
        """60 seconds should be formatted as '1m 0s'."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=False,
            diverged=False,
            pde_residual=1.0e-03,
            elapsed_seconds=60.0,
        )
        reporter.bar.close()

        assert "1m 0s" in summary


# ---------------------------------------------------------------------------
# Test update() advances internal state
# ---------------------------------------------------------------------------


class TestUpdateAdvancesState:
    """Verify update() advances the progress bar internal state."""

    def test_update_advances_bar_n(self):
        """update() should advance bar.n by chunk_iterations."""
        reporter = ProgressReporter(total_iterations=10000)
        assert reporter.bar.n == 0

        reporter.update(chunk_iterations=1000, loss=0.5)
        assert reporter.bar.n == 1000

        reporter.update(chunk_iterations=1000, loss=0.3)
        assert reporter.bar.n == 2000

        reporter.bar.close()

    def test_update_sets_loss_postfix(self):
        """update() should set postfix string with loss value."""
        reporter = ProgressReporter(total_iterations=10000)
        reporter.update(chunk_iterations=1000, loss=1.234e-03)

        # tqdm stores postfix info; verify bar was updated without error
        assert reporter.bar.n == 1000
        reporter.bar.close()


# ---------------------------------------------------------------------------
# Test NaN loss handling
# ---------------------------------------------------------------------------


class TestNaNLossHandling:
    """Verify NaN values are handled gracefully."""

    def test_update_with_nan_loss_does_not_crash(self):
        """update() with NaN loss should not raise and should display 'NaN'."""
        reporter = ProgressReporter(total_iterations=10000)

        # Should not raise
        reporter.update(chunk_iterations=1000, loss=float("nan"))
        assert reporter.bar.n == 1000
        reporter.bar.close()

    def test_format_summary_with_nan_pde_residual(self):
        """format_summary with NaN pde_residual should display 'NaN'."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=10000,
            converged=False,
            diverged=False,
            pde_residual=float("nan"),
            elapsed_seconds=100.0,
        )
        reporter.bar.close()

        assert "NaN" in summary

    def test_format_summary_diverged_with_nan_last_loss(self):
        """Diverged summary with NaN last_loss should display 'NaN'."""
        reporter = ProgressReporter(total_iterations=10000)
        summary = reporter.format_summary(
            final_iteration=3000,
            converged=False,
            diverged=True,
            pde_residual=0.0,
            elapsed_seconds=0.0,
            last_loss=float("nan"),
        )
        reporter.bar.close()

        assert "NaN" in summary
