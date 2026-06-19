# Feature: pinn-blast-surrogate, Property 5: Sensor Data Physical Bounds Filtering
"""Property-based tests for inverse solver sensor data filtering.

Tests that the InverseBlastPINN.validate_sensor_data method correctly
identifies and excludes physically invalid sensor readings (negative
pressure or pressure exceeding KB maximum for Z=0.5).

**Validates: Requirements 2.5**
"""

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.inverse_solver import InverseBlastPINN


@pytest.mark.property
@settings(max_examples=30)
@given(
    n_valid=st.integers(min_value=2, max_value=20),
    n_negative=st.integers(min_value=0, max_value=10),
    n_exceeds_max=st.integers(min_value=0, max_value=10),
    R=st.floats(min_value=1.0, max_value=100.0),
)
def test_sensor_data_physical_bounds_filtering(
    n_valid: int, n_negative: int, n_exceeds_max: int, R: float
) -> None:
    """Property 5: Sensor Data Physical Bounds Filtering.

    For any sensor data array containing N_invalid readings that violate
    physical bounds (negative pressure during positive phase or pressure
    exceeding KB maximum for Z=0.5), the Inverse PINN sensor validation
    SHALL exclude exactly N_invalid readings and return the valid subset
    with the correct excluded count.

    **Validates: Requirements 2.5**
    """
    n_invalid = n_negative + n_exceeds_max
    # Ensure at least some valid entries remain (method raises if all invalid)
    assume(n_valid >= 1)

    # Create the inverse PINN instance
    solver = InverseBlastPINN(device="cpu")

    # Compute KB maximum overpressure for Z=0.5 (same threshold used by the method)
    P_max = solver.kb_model.compute_P_so(0.5)

    # Generate valid sensor readings: positive pressure strictly within bounds
    # Time values in [0, 1] seconds, pressure in (0, P_max) exclusive
    valid_times = np.linspace(0.0, 1.0, n_valid)
    valid_pressures = np.random.uniform(1.0, P_max * 0.99, size=n_valid)
    valid_data = np.column_stack([valid_times, valid_pressures])

    # Generate invalid readings with negative pressure
    neg_times = np.linspace(0.0, 1.0, n_negative) if n_negative > 0 else np.array([]).reshape(0,)
    neg_pressures = np.random.uniform(-1e6, -1.0, size=n_negative) if n_negative > 0 else np.array([]).reshape(0,)
    neg_data = np.column_stack([neg_times, neg_pressures]) if n_negative > 0 else np.empty((0, 2))

    # Generate invalid readings exceeding KB max
    exceed_times = np.linspace(0.0, 1.0, n_exceeds_max) if n_exceeds_max > 0 else np.array([]).reshape(0,)
    exceed_pressures = np.random.uniform(P_max * 1.01, P_max * 10.0, size=n_exceeds_max) if n_exceeds_max > 0 else np.array([]).reshape(0,)
    exceed_data = np.column_stack([exceed_times, exceed_pressures]) if n_exceeds_max > 0 else np.empty((0, 2))

    # Combine all data: valid + negative + exceeding
    all_data = np.vstack([valid_data, neg_data, exceed_data])

    # Shuffle to randomize order (filtering should be order-independent)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(all_data))
    shuffled_data = all_data[perm]

    # Run validation
    result_data, n_excluded = solver.validate_sensor_data(shuffled_data, R)

    # Assert: excluded count matches exactly the number of injected invalid entries
    assert n_excluded == n_invalid, (
        f"Expected {n_invalid} excluded readings, got {n_excluded}"
    )

    # Assert: valid_data contains exactly the valid entries (correct count)
    assert len(result_data) == n_valid, (
        f"Expected {n_valid} valid readings, got {len(result_data)}"
    )

    # Assert: no invalid entries remain in valid_data
    # All pressures should be >= 0 and <= P_max
    assert np.all(result_data[:, 1] >= 0.0), (
        "Found negative pressure in filtered valid data"
    )
    assert np.all(result_data[:, 1] <= P_max), (
        "Found pressure exceeding KB max in filtered valid data"
    )
