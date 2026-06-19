"""Property-based tests for PINN Trainer convergence and divergence detection.

Feature: pinn-blast-surrogate, Property 12: Convergence Detection Correctness
Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
**Validates: Requirements 5.4, 5.7**
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.models import TrainingConfig
from src.trainer import PINNTrainer


# ---------------------------------------------------------------------------
# Strategies for generating loss trajectories
# ---------------------------------------------------------------------------

# Positive finite floats suitable for loss values
positive_loss = st.floats(min_value=1e-8, max_value=1e6, allow_nan=False, allow_infinity=False)

# Iterations after 1000 (where divergence detection is active)
post_warmup_iteration = st.integers(min_value=1001, max_value=100000)

# Iterations at or before 1000 (where divergence detection is inactive)
warmup_iteration = st.integers(min_value=0, max_value=1000)


# ---------------------------------------------------------------------------
# Property 13: Divergence Detection Correctness
# ---------------------------------------------------------------------------


class TestDivergenceDetection:
    """Property tests for PINNTrainer.check_divergence."""

    # --- Sub-property 1: NaN loss always triggers divergence ---

    @given(
        baseline_loss=positive_loss,
        iteration=st.integers(min_value=0, max_value=100000),
    )
    @settings(max_examples=25)
    def test_nan_loss_always_triggers_divergence(
        self, baseline_loss: float, iteration: int
    ):
        """NaN loss triggers divergence regardless of iteration or baseline.

        Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
        **Validates: Requirements 5.7**
        """
        config = TrainingConfig()
        trainer = PINNTrainer(config)

        result = trainer.check_divergence(float("nan"), baseline_loss, iteration)
        assert result is True, (
            f"NaN loss should always trigger divergence, "
            f"but got False at iteration={iteration}, baseline={baseline_loss}"
        )

    # --- Sub-property 2: Loss exceeding 10x baseline for more than
    #     divergence_patience consecutive calls after iter 1000 triggers halt ---

    @given(
        baseline_loss=st.floats(min_value=1e-6, max_value=1e4, allow_nan=False, allow_infinity=False),
        multiplier_extra=st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
        start_iteration=st.integers(min_value=1001, max_value=50000),
    )
    @settings(max_examples=25)
    def test_sustained_explosion_triggers_divergence(
        self,
        baseline_loss: float,
        multiplier_extra: float,
        start_iteration: int,
    ):
        """Loss > 10x baseline for more than 2000 consecutive iterations after iter 1000 triggers halt.

        The requirement states "more than 2000 consecutive iterations" so the
        divergence counter must exceed the patience value (> 2000), meaning
        2001 consecutive divergent calls are needed to trigger.

        Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
        **Validates: Requirements 5.7**
        """
        config = TrainingConfig()
        trainer = PINNTrainer(config)

        # The exploding loss: always above 10x baseline
        exploding_loss = baseline_loss * config.divergence_multiplier + baseline_loss * multiplier_extra + 1e-10

        # Simulate patience+1 consecutive divergent iterations (need > patience)
        patience = config.divergence_patience  # 2000
        required_calls = patience + 1  # 2001 calls needed to exceed patience
        triggered = False

        for i in range(required_calls):
            iteration = start_iteration + i
            result = trainer.check_divergence(exploding_loss, baseline_loss, iteration)
            if result:
                triggered = True
                # Should trigger at exactly the (patience+1)-th call
                assert i == patience, (
                    f"Divergence triggered at call {i+1}, expected at call {required_calls}"
                )
                break

        assert triggered, (
            f"Divergence should trigger after {required_calls} consecutive calls "
            f"with loss={exploding_loss} > {config.divergence_multiplier}*baseline={baseline_loss}"
        )

    # --- Sub-property 3: Normal loss histories never trigger divergence ---

    @given(
        baseline_loss=st.floats(min_value=1e-6, max_value=1e4, allow_nan=False, allow_infinity=False),
        loss_fraction=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
        n_iterations=st.integers(min_value=1, max_value=5000),
        start_iteration=post_warmup_iteration,
    )
    @settings(max_examples=25)
    def test_normal_loss_never_triggers_divergence(
        self,
        baseline_loss: float,
        loss_fraction: float,
        n_iterations: int,
        start_iteration: int,
    ):
        """Loss below 10x baseline threshold never triggers divergence.

        Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
        **Validates: Requirements 5.7**
        """
        config = TrainingConfig()
        trainer = PINNTrainer(config)

        # Normal loss: at or below the threshold (strictly below 10x)
        normal_loss = baseline_loss * config.divergence_multiplier * loss_fraction

        for i in range(n_iterations):
            iteration = start_iteration + i
            result = trainer.check_divergence(normal_loss, baseline_loss, iteration)
            assert result is False, (
                f"Normal loss ({normal_loss}) should not trigger divergence, "
                f"but triggered at iteration {iteration} (call {i+1})"
            )

    # --- Sub-property 4: Counter resets when loss drops back to normal ---

    @given(
        baseline_loss=st.floats(min_value=1e-6, max_value=1e4, allow_nan=False, allow_infinity=False),
        divergent_calls=st.integers(min_value=1, max_value=2000),
        normal_calls_after=st.integers(min_value=1, max_value=100),
        start_iteration=st.integers(min_value=1001, max_value=40000),
    )
    @settings(max_examples=25)
    def test_counter_resets_when_loss_normalizes(
        self,
        baseline_loss: float,
        divergent_calls: int,
        normal_calls_after: int,
        start_iteration: int,
    ):
        """Counter resets when loss drops back below threshold.

        After some divergent iterations (at most patience, so no trigger), if
        loss returns to normal, the counter resets and another full patience+1
        period is needed to trigger again.

        Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
        **Validates: Requirements 5.7**
        """
        config = TrainingConfig()
        trainer = PINNTrainer(config)
        patience = config.divergence_patience  # 2000

        # Exploding loss above threshold
        exploding_loss = baseline_loss * config.divergence_multiplier * 1.5 + 1e-10
        # Normal loss below threshold
        normal_loss = baseline_loss * 0.5

        # Phase 1: Some divergent calls (at most patience, so no trigger)
        iteration = start_iteration
        for i in range(divergent_calls):
            result = trainer.check_divergence(exploding_loss, baseline_loss, iteration)
            assert result is False, (
                f"Should not trigger at or before patience: "
                f"triggered at divergent call {i+1}/{divergent_calls}"
            )
            iteration += 1

        # Phase 2: Normal loss resets the counter
        for i in range(normal_calls_after):
            result = trainer.check_divergence(normal_loss, baseline_loss, iteration)
            assert result is False, (
                f"Normal loss should never trigger divergence"
            )
            iteration += 1

        # Phase 3: Another round of divergent calls - needs full patience+1 again
        # Do patience calls, none should trigger (counter was reset, need > patience)
        calls_to_do = min(patience, 100)  # Limit for test speed
        for i in range(calls_to_do):
            result = trainer.check_divergence(exploding_loss, baseline_loss, iteration)
            assert result is False, (
                f"After reset, should not trigger at or before patience again: "
                f"triggered at call {i+1}/{calls_to_do}"
            )
            iteration += 1

    # --- Additional edge case: iterations <= 1000 never trigger ---

    @given(
        current_loss=st.floats(min_value=1e-8, max_value=1e10, allow_nan=False, allow_infinity=False),
        baseline_loss=st.floats(min_value=1e-8, max_value=1e4, allow_nan=False, allow_infinity=False),
        iteration=warmup_iteration,
    )
    @settings(max_examples=25)
    def test_warmup_iterations_never_trigger_divergence(
        self,
        current_loss: float,
        baseline_loss: float,
        iteration: int,
    ):
        """Iterations <= 1000 never trigger divergence (except NaN).

        Feature: pinn-blast-surrogate, Property 13: Divergence Detection Correctness
        **Validates: Requirements 5.7**
        """
        config = TrainingConfig()
        trainer = PINNTrainer(config)

        # Even with very high loss, iterations <= 1000 should not trigger
        result = trainer.check_divergence(current_loss, baseline_loss, iteration)
        assert result is False, (
            f"Iterations <= 1000 should not trigger divergence, "
            f"but triggered at iteration={iteration} with loss={current_loss}"
        )



# ---------------------------------------------------------------------------
# Property 12: Convergence Detection Correctness
# ---------------------------------------------------------------------------


# Feature: pinn-blast-surrogate, Property 12: Convergence Detection Correctness
@pytest.mark.property
@settings(max_examples=25, suppress_health_check=[], deadline=None)
@given(
    prefix_length=st.integers(min_value=0, max_value=200),
    prefix_scale=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    window_mean=st.floats(min_value=1e-10, max_value=9.9e-5, allow_nan=False, allow_infinity=False),
)
def test_convergence_fires_when_mean_below_threshold(
    prefix_length: int, prefix_scale: float, window_mean: float
) -> None:
    """Property 12: Loss histories with mean of last 500 < 1e-4 trigger convergence.

    For any loss history sequence where the mean of the last 500 values is below 1e-4,
    the PINN Trainer convergence detector SHALL fire.

    **Validates: Requirements 5.4**
    """
    config = TrainingConfig()
    trainer = PINNTrainer(config)
    window = config.convergence_window  # 500

    # Build a loss history with the last `window` entries having mean = window_mean < 1e-4
    prefix = [prefix_scale] * prefix_length
    converging_tail = [window_mean] * window

    loss_history = prefix + converging_tail

    assert trainer.check_convergence(loss_history) is True, (
        f"Convergence should fire: mean of last {window} = {window_mean:.2e} < 1e-4, "
        f"but check_convergence returned False. "
        f"History length={len(loss_history)}, prefix_length={prefix_length}"
    )


@pytest.mark.property
@settings(max_examples=25, suppress_health_check=[], deadline=None)
@given(
    prefix_length=st.integers(min_value=0, max_value=200),
    prefix_scale=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    window_mean=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_convergence_does_not_fire_when_mean_above_threshold(
    prefix_length: int, prefix_scale: float, window_mean: float
) -> None:
    """Property 12: Loss histories with mean of last 500 >= 1e-4 do NOT trigger convergence.

    For any loss history where the mean of the last 500 values is >= 1e-4,
    the convergence detector SHALL NOT fire.

    **Validates: Requirements 5.4**
    """
    config = TrainingConfig()
    trainer = PINNTrainer(config)
    window = config.convergence_window  # 500

    prefix = [prefix_scale] * prefix_length
    non_converging_tail = [window_mean] * window

    loss_history = prefix + non_converging_tail

    assert trainer.check_convergence(loss_history) is False, (
        f"Convergence should NOT fire: mean of last {window} = {window_mean:.2e} >= 1e-4, "
        f"but check_convergence returned True. "
        f"History length={len(loss_history)}, prefix_length={prefix_length}"
    )


@pytest.mark.property
@settings(max_examples=25, suppress_health_check=[], deadline=None)
@given(
    history_length=st.integers(min_value=0, max_value=499),
    value=st.floats(min_value=1e-10, max_value=9.9e-5, allow_nan=False, allow_infinity=False),
)
def test_convergence_does_not_fire_when_history_too_short(
    history_length: int, value: float
) -> None:
    """Property 12 edge case: History shorter than window returns False regardless of values.

    Even if all values are well below the convergence threshold, the detector
    SHALL NOT fire if the history has fewer than convergence_window (500) entries.

    **Validates: Requirements 5.4**
    """
    config = TrainingConfig()
    trainer = PINNTrainer(config)

    loss_history = [value] * history_length

    assert trainer.check_convergence(loss_history) is False, (
        f"Convergence should NOT fire with short history: "
        f"length={history_length} < window={config.convergence_window}, "
        f"but check_convergence returned True."
    )
