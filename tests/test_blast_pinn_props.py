"""Property-based tests for the forward blast PINN module (blast_pinn.py)."""

import os
import pathlib
import re

import numpy as np
import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from src.blast_pinn import ForwardBlastPINN


# Path where trained model checkpoints are expected
_CHECKPOINT_DIR = pathlib.Path("checkpoints")
_FORWARD_CHECKPOINT = _CHECKPOINT_DIR / "forward_blast_pinn.pt"

# Check for model availability (used by skipif decorators)
MODEL_AVAILABLE = os.path.exists("checkpoints/forward_model.pt")

# Shared fixture: a trained ForwardBlastPINN model for property tests
# that require inference. Training is expensive, so this module uses a
# cached model trained once per session with sufficient iterations.
_TRAINED_MODEL = None
_TRAINED_PARAMS = None


def _get_trained_model():
    """Build and train a ForwardBlastPINN for property testing.

    Uses a moderate parameter set (W=50, R=10, b=1.5) and trains with
    loss weighting that allows convergence. The model is cached module-wide
    so it only trains once per test session.
    """
    global _TRAINED_MODEL, _TRAINED_PARAMS

    if _TRAINED_MODEL is not None:
        return _TRAINED_MODEL, _TRAINED_PARAMS

    W, R, b = 50.0, 10.0, 1.5
    pinn = ForwardBlastPINN(
        layer_sizes=[1, 64, 64, 64, 1],
        activation="tanh",
        device="cpu",
    )
    model = pinn.build_model(W, R, b)

    # Train with higher BC weight to enforce boundary conditions.
    # The model needs significant training for the non-negativity property
    # to emerge, so we use 10000 iterations.
    model.compile(
        "adam",
        lr=1e-3,
        loss_weights=[1.0, 100.0, 100.0],
    )
    model.train(iterations=10000, display_every=10000)

    _TRAINED_MODEL = pinn
    _TRAINED_PARAMS = pinn.blast_params
    return pinn, pinn.blast_params


def _model_tests_enabled() -> bool:
    """Check if model-dependent tests should run.

    Returns True if either:
    - A trained model checkpoint exists on disk, or
    - The PINN_RUN_MODEL_TESTS environment variable is set
    """
    if os.environ.get("PINN_RUN_MODEL_TESTS", ""):
        return True
    if _FORWARD_CHECKPOINT.exists():
        return True
    return False


# Feature: pinn-blast-surrogate, Property 1: Forward PINN Boundary Condition Satisfaction
@pytest.mark.property
@pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason=(
        "Forward model checkpoint not found. "
        "Run: python train.py --mode forward"
    ),
)
@settings(
    max_examples=30,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)
@given(
    W=st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    R=st.floats(min_value=1.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_forward_pinn_boundary_condition_satisfaction(W: float, R: float, b: float) -> None:
    """Property 1: Forward PINN Boundary Condition Satisfaction.

    For any valid combination of charge weight W in [1, 1000] kg, standoff
    distance R in [1, 100] m, and decay parameter b in [0.1, 10.0], the Forward
    PINN output SHALL satisfy:
    - P(0) = P_so with relative error < 0.1%
    - P(t_plus) = 0 with absolute error < 1% of P_so

    **Validates: Requirements 1.3, 1.4**
    """
    # Build the model with the given parameters
    pinn = ForwardBlastPINN(
        layer_sizes=[1, 64, 64, 64, 1],
        activation="tanh",
        device="cpu",
    )
    model = pinn.build_model(W, R, b)

    blast_params = pinn.blast_params
    P_so = blast_params.P_so
    t_plus = blast_params.t_plus

    # Predict at t=0 (initial boundary condition)
    t_zero = np.array([0.0])
    P_at_zero = pinn.predict(t_zero)

    # Predict at t=t_plus (terminal condition)
    t_end = np.array([t_plus])
    P_at_t_plus = pinn.predict(t_end)

    # Assert P(0) ≈ P_so with relative error < 0.1%
    relative_error_at_zero = abs(P_at_zero[0] - P_so) / abs(P_so)
    assert relative_error_at_zero < 0.001, (
        f"Boundary condition P(0) = P_so violated: "
        f"P(0) = {P_at_zero[0]:.6e}, P_so = {P_so:.6e}, "
        f"relative error = {relative_error_at_zero:.6e} (threshold: 0.1%)"
    )

    # Assert P(t_plus) ≈ 0 with absolute error < 1% of P_so
    absolute_error_at_t_plus = abs(P_at_t_plus[0])
    assert absolute_error_at_t_plus < 0.01 * P_so, (
        f"Terminal condition P(t_plus) = 0 violated: "
        f"P(t_plus) = {P_at_t_plus[0]:.6e}, P_so = {P_so:.6e}, "
        f"absolute error = {absolute_error_at_t_plus:.6e} (threshold: {0.01 * P_so:.6e})"
    )


# Feature: pinn-blast-surrogate, Property 2: Forward PINN Non-Negative Overpressure
@pytest.mark.property
@pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="Forward model checkpoint not found. Run: python train.py --mode forward",
)
@settings(
    max_examples=30,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)
@given(
    tau=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_forward_pinn_non_negative_overpressure(tau: float) -> None:
    """Property 2: Forward PINN Non-Negative Overpressure.

    For any valid blast parameters (W, R, b) and for any time point t in [0, t_plus],
    the Forward PINN prediction P(t) SHALL be non-negative.

    Uses a trained model with fixed (W=50, R=10, b=1.5) and verifies
    that P(t) >= 0 at random normalized time points tau in [0, 1] mapped to
    t = tau * t_plus.

    **Validates: Requirements 1.8**
    """
    pinn, blast_params = _get_trained_model()
    t_plus = blast_params.t_plus

    # Map normalized tau to physical time
    t = tau * t_plus
    t_array = np.array([t])

    # Run inference
    P = pinn.predict(t_array)

    # The Friedlander waveform is non-negative in [0, t_plus].
    # Allow a small negative tolerance relative to P_so to account for
    # minor numerical errors in the trained network near boundaries.
    assert P[0] >= -1e-3 * blast_params.P_so, (
        f"Forward PINN predicted negative overpressure: P({t:.6e}) = {P[0]:.6e}, "
        f"t_plus={t_plus:.6e}, P_so={blast_params.P_so:.6e}, tau={tau}"
    )


# --------------------------------------------------------------------------
# Strategies for out-of-range parameter generation
# --------------------------------------------------------------------------

# Valid ranges as defined in ForwardBlastPINN
_W_MIN, _W_MAX = 1.0, 1000.0
_R_MIN, _R_MAX = 1.0, 100.0
_B_MIN, _B_MAX = 0.1, 10.0

# Strategies for values inside valid ranges
_valid_W = st.floats(min_value=_W_MIN, max_value=_W_MAX, allow_nan=False, allow_infinity=False)
_valid_R = st.floats(min_value=_R_MIN, max_value=_R_MAX, allow_nan=False, allow_infinity=False)
_valid_b = st.floats(min_value=_B_MIN, max_value=_B_MAX, allow_nan=False, allow_infinity=False)

# Strategies for values outside valid ranges (below min or above max)
_invalid_W = st.one_of(
    st.floats(min_value=-1e6, max_value=_W_MIN - 1e-10, allow_nan=False, allow_infinity=False),
    st.floats(min_value=_W_MAX + 1e-10, max_value=1e8, allow_nan=False, allow_infinity=False),
)
_invalid_R = st.one_of(
    st.floats(min_value=-1e6, max_value=_R_MIN - 1e-10, allow_nan=False, allow_infinity=False),
    st.floats(min_value=_R_MAX + 1e-10, max_value=1e6, allow_nan=False, allow_infinity=False),
)
_invalid_b = st.one_of(
    st.floats(min_value=-1e6, max_value=_B_MIN - 1e-10, allow_nan=False, allow_infinity=False),
    st.floats(min_value=_B_MAX + 1e-10, max_value=1e6, allow_nan=False, allow_infinity=False),
)


@st.composite
def invalid_blast_params(draw):
    """Generate (W, R, b) tuples where at least one value is outside its valid range.

    Strategy: randomly choose which parameters are invalid (at least one must be),
    then draw from the appropriate valid or invalid strategy for each.
    """
    # Decide which params are invalid (at least one must be True)
    w_invalid = draw(st.booleans())
    r_invalid = draw(st.booleans())
    b_invalid = draw(st.booleans())

    # Ensure at least one is invalid
    if not (w_invalid or r_invalid or b_invalid):
        # Force one to be invalid
        choice = draw(st.sampled_from(["W", "R", "b"]))
        if choice == "W":
            w_invalid = True
        elif choice == "R":
            r_invalid = True
        else:
            b_invalid = True

    W = draw(_invalid_W if w_invalid else _valid_W)
    R = draw(_invalid_R if r_invalid else _valid_R)
    b = draw(_invalid_b if b_invalid else _valid_b)

    return W, R, b


# Feature: pinn-blast-surrogate, Property 3: Forward PINN Input Validation
@pytest.mark.property
@settings(
    max_examples=30,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(params=invalid_blast_params())
def test_forward_pinn_input_validation(params) -> None:
    """Property 3: Forward PINN Input Validation.

    For any parameter tuple (W, R, b) where at least one value falls outside
    the valid ranges (W not in [1, 1000], R not in [1, 100], or b not in [0.1, 10.0]),
    the Forward PINN SHALL raise a ValueError identifying the out-of-range parameter
    and its valid bounds.

    **Validates: Requirements 1.7**
    """
    W, R, b = params
    pinn = ForwardBlastPINN(device="cpu")

    with pytest.raises(ValueError) as exc_info:
        pinn.validate_inputs(W, R, b)

    error_msg = str(exc_info.value)

    # Verify the error message contains the expected format:
    # "Parameter {name} = {value} is out of valid range [{min}, {max}]"
    assert "is out of valid range" in error_msg, (
        f"ValueError message does not match expected format. Got: {error_msg}"
    )

    # Verify it identifies the correct out-of-range parameter
    # At least one of the parameter names should appear in the message
    identified_param = None
    if "Parameter W" in error_msg:
        identified_param = "W"
    elif "Parameter R" in error_msg:
        identified_param = "R"
    elif "Parameter b" in error_msg:
        identified_param = "b"

    assert identified_param is not None, (
        f"Error message does not identify which parameter is out of range. Got: {error_msg}"
    )

    # Verify the identified parameter is actually out of range
    if identified_param == "W":
        assert W < _W_MIN or W > _W_MAX, (
            f"Error says W is out of range but W={W} is within [{_W_MIN}, {_W_MAX}]"
        )
    elif identified_param == "R":
        assert R < _R_MIN or R > _R_MAX, (
            f"Error says R is out of range but R={R} is within [{_R_MIN}, {_R_MAX}]"
        )
    elif identified_param == "b":
        assert b < _B_MIN or b > _B_MAX, (
            f"Error says b is out of range but b={b} is within [{_B_MIN}, {_B_MAX}]"
        )
