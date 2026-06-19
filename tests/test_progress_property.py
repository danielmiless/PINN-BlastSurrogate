"""Property-based tests for the progress reporter module (src/progress.py).

Feature: repo-polish-and-colab, Property 2: Training summary contains all required fields
Feature: repo-polish-and-colab, Property 3: Divergence summary contains halt iteration and last loss
"""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.progress import ProgressReporter


# --- Strategies ---

# final_iteration ∈ [1, 1_000_000]
iterations_strategy = st.integers(min_value=1, max_value=1_000_000)

# pde_residual ∈ (0, 1e6) — exclude 0 and subnormals that don't format well
pde_residual_strategy = st.floats(
    min_value=1e-300, max_value=1e6, allow_nan=False, allow_infinity=False
).filter(lambda x: x > 0)

# elapsed_seconds ∈ (0, 86400)
elapsed_seconds_strategy = st.floats(
    min_value=0.01, max_value=86400.0, allow_nan=False, allow_infinity=False
).filter(lambda x: x > 0)


@st.composite
def normal_completion_inputs(draw):
    """Generate valid inputs for a normal (non-diverged) training summary.

    When converged=True, convergence_iteration ∈ [1, final_iteration].
    When converged=False, convergence_iteration is None.
    """
    final_iteration = draw(iterations_strategy)
    converged = draw(st.booleans())
    pde_residual = draw(pde_residual_strategy)
    elapsed_seconds = draw(elapsed_seconds_strategy)

    if converged:
        convergence_iteration = draw(
            st.integers(min_value=1, max_value=final_iteration)
        )
    else:
        convergence_iteration = None

    return {
        "final_iteration": final_iteration,
        "converged": converged,
        "pde_residual": pde_residual,
        "elapsed_seconds": elapsed_seconds,
        "convergence_iteration": convergence_iteration,
    }


# Feature: repo-polish-and-colab, Property 2: Training summary contains all required fields
@pytest.mark.property
@settings(max_examples=25)
@given(inputs=normal_completion_inputs())
def test_training_summary_contains_required_fields(inputs: dict) -> None:
    """Property 2: Training summary contains all required fields (normal completion).

    For any valid combination of (final_iteration ∈ [1, 1_000_000],
    converged ∈ {True, False}, pde_residual ∈ (0, 1e6),
    elapsed_seconds ∈ (0, 86400), convergence_iteration ∈ [1, final_iteration]
    when converged=True), the string returned by format_summary() SHALL contain:
    the final_iteration as a substring, the pde_residual in scientific notation,
    and the elapsed time formatted as Xm Ys. When converged=True, the string
    SHALL additionally contain the convergence_iteration value.

    **Validates: Requirements 2.3, 2.4**
    """
    reporter = ProgressReporter.__new__(ProgressReporter)
    summary = reporter.format_summary(
        final_iteration=inputs["final_iteration"],
        converged=inputs["converged"],
        diverged=False,
        pde_residual=inputs["pde_residual"],
        elapsed_seconds=inputs["elapsed_seconds"],
        convergence_iteration=inputs["convergence_iteration"],
    )

    # 1. Summary contains the final_iteration as a substring
    assert str(inputs["final_iteration"]) in summary, (
        f"final_iteration {inputs['final_iteration']} not found in summary: {summary}"
    )

    # 2. Summary contains pde_residual in scientific notation (e.g., 1.23e-04)
    sci_notation_pattern = r"\d+\.\d+e[+-]\d+"
    assert re.search(sci_notation_pattern, summary), (
        f"No scientific notation found in summary: {summary}"
    )

    # Verify the scientific notation value corresponds to the pde_residual
    expected_residual_str = f"{inputs['pde_residual']:.2e}"
    assert expected_residual_str in summary, (
        f"Expected PDE residual '{expected_residual_str}' not found in summary: {summary}"
    )

    # 3. Summary contains elapsed time formatted as Xm Ys
    minutes = int(inputs["elapsed_seconds"]) // 60
    seconds = int(inputs["elapsed_seconds"]) % 60
    expected_time_str = f"{minutes}m {seconds}s"
    assert expected_time_str in summary, (
        f"Expected time format '{expected_time_str}' not found in summary: {summary}"
    )

    # 4. When converged=True, summary contains convergence_iteration
    if inputs["converged"]:
        assert str(inputs["convergence_iteration"]) in summary, (
            f"convergence_iteration {inputs['convergence_iteration']} "
            f"not found in summary when converged=True: {summary}"
        )


# Feature: repo-polish-and-colab, Property 3: Divergence summary contains halt iteration and last loss
@pytest.mark.property
@settings(max_examples=25)
@given(
    final_iteration=st.integers(min_value=1, max_value=1_000_000),
    last_loss=st.floats(
        min_value=1e-300, max_value=1e20, allow_nan=False, allow_infinity=False
    ).filter(lambda x: x > 0),
)
def test_divergence_summary_contains_halt_iteration_and_last_loss(
    final_iteration: int, last_loss: float
) -> None:
    """Property 3: Divergence summary contains halt iteration and last loss.

    For any valid combination of (final_iteration ∈ [1, 1_000_000],
    last_loss ∈ (0, 1e20)), the string returned by format_summary() with
    diverged=True SHALL contain: the substring 'diverged' (case-insensitive),
    the final_iteration as a substring, and the last_loss value.

    **Validates: Requirements 2.5**
    """
    reporter = ProgressReporter.__new__(ProgressReporter)

    summary = reporter.format_summary(
        final_iteration=final_iteration,
        converged=False,
        diverged=True,
        pde_residual=0.0,
        elapsed_seconds=0.0,
        convergence_iteration=None,
        last_loss=last_loss,
    )

    # Summary must contain "diverged" (case-insensitive)
    assert "diverged" in summary.lower(), (
        f"Summary does not contain 'diverged': {summary!r}"
    )

    # Summary must contain the final_iteration as a substring
    assert str(final_iteration) in summary, (
        f"Summary does not contain final_iteration {final_iteration}: {summary!r}"
    )

    # Summary must contain the last_loss value (formatted in scientific notation)
    loss_str = f"{last_loss:.2e}"
    assert loss_str in summary, (
        f"Summary does not contain last_loss {loss_str}: {summary!r}"
    )
