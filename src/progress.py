"""Concise training progress display using tqdm.

This module provides a ProgressReporter class that wraps tqdm to display
training progress and formatted summaries for the PINN training pipeline.
"""

import math
from typing import Optional

from tqdm import tqdm


class ProgressReporter:
    """Concise training progress display using tqdm.

    Integrates with the chunk-based training loop in PINNTrainer to show
    a progress bar with current loss, and prints a formatted summary
    at the end of training.

    Attributes:
        total_iterations: Total iterations for the training run.
        bar: tqdm progress bar instance.
    """

    def __init__(self, total_iterations: int) -> None:
        """Initialize with total iteration count.

        Args:
            total_iterations: The total number of iterations planned for training.
        """
        self.total_iterations = total_iterations
        self.bar = tqdm(
            total=total_iterations,
            desc="Training",
            unit="iter",
            dynamic_ncols=True,
        )

    def update(self, chunk_iterations: int, loss: float) -> None:
        """Update progress bar by chunk_iterations, display current loss.

        Args:
            chunk_iterations: Number of iterations completed in this chunk.
            loss: Current total loss value at end of chunk.
        """
        if math.isnan(loss):
            self.bar.set_postfix_str("loss: NaN")
        else:
            self.bar.set_postfix_str(f"loss: {loss:.4e}")
        self.bar.update(chunk_iterations)

    def finish(
        self,
        final_iteration: int,
        converged: bool,
        diverged: bool,
        pde_residual: float,
        elapsed_seconds: float,
        convergence_iteration: Optional[int] = None,
        last_loss: Optional[float] = None,
    ) -> None:
        """Close progress bar and print summary line.

        Args:
            final_iteration: The iteration at which training ended.
            converged: Whether training achieved convergence.
            diverged: Whether training was halted due to divergence.
            pde_residual: Final PDE residual loss value.
            elapsed_seconds: Total elapsed training time in seconds.
            convergence_iteration: Iteration at which convergence was detected
                (only relevant when converged=True).
            last_loss: Last recorded loss value (used in divergence summary).
        """
        self.bar.close()
        summary = self.format_summary(
            final_iteration=final_iteration,
            converged=converged,
            diverged=diverged,
            pde_residual=pde_residual,
            elapsed_seconds=elapsed_seconds,
            convergence_iteration=convergence_iteration,
            last_loss=last_loss,
        )
        print(summary)

    def format_summary(
        self,
        final_iteration: int,
        converged: bool,
        diverged: bool,
        pde_residual: float,
        elapsed_seconds: float,
        convergence_iteration: Optional[int] = None,
        last_loss: Optional[float] = None,
    ) -> str:
        """Format the training summary as a string.

        This is a pure function (aside from self) that can be tested independently.

        Args:
            final_iteration: The iteration at which training ended.
            converged: Whether training achieved convergence.
            diverged: Whether training was halted due to divergence.
            pde_residual: Final PDE residual loss value.
            elapsed_seconds: Total elapsed training time in seconds.
            convergence_iteration: Iteration at which convergence was detected.
            last_loss: Last recorded loss value (used in divergence summary).

        Returns:
            Formatted summary string.

        Examples:
            Normal completion with convergence:
                ✓ Training complete: 10000 iters | converged @ iter 7500 | PDE residual: 1.23e-04 | Time: 3m 42s

            Normal completion without convergence:
                ✓ Training complete: 10000 iters | not converged | PDE residual: 5.67e-03 | Time: 5m 10s

            Divergence:
                ✗ Training halted: diverged @ iter 3200 | last loss: 1.45e+08
        """
        if diverged:
            loss_str = self._format_loss(last_loss)
            return (
                f"\u2717 Training halted: diverged @ iter {final_iteration}"
                f" | last loss: {loss_str}"
            )

        # Normal completion (converged or not)
        minutes = int(elapsed_seconds) // 60
        seconds = int(elapsed_seconds) % 60
        time_str = f"{minutes}m {seconds}s"

        residual_str = self._format_loss(pde_residual)

        if converged and convergence_iteration is not None:
            status = f"converged @ iter {convergence_iteration}"
        else:
            status = "not converged"

        return (
            f"\u2713 Training complete: {final_iteration} iters"
            f" | {status}"
            f" | PDE residual: {residual_str}"
            f" | Time: {time_str}"
        )

    @staticmethod
    def _format_loss(value: Optional[float]) -> str:
        """Format a loss value, handling NaN and None gracefully.

        Args:
            value: The loss value to format.

        Returns:
            Formatted string representation of the loss.
        """
        if value is None:
            return "NaN"
        if math.isnan(value):
            return "NaN"
        return f"{value:.2e}"
