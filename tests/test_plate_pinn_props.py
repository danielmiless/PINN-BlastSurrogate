"""Property-based tests for the plate PINN module (plate_pinn.py)."""

import os

import numpy as np
import pytest
from hypothesis import given, settings, HealthCheck, assume
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays as st_arrays

from src.models import PlateParameters
from src.plate_pinn import PlatePINN


PLATE_MODEL_AVAILABLE = os.path.exists("checkpoints/plate_model.pt")


# Feature: pinn-blast-surrogate, Property 6: Plate PINN Boundary Condition Satisfaction
@pytest.mark.property
@pytest.mark.skipif(
    not PLATE_MODEL_AVAILABLE,
    reason="Plate model checkpoint not found. Run: python train.py --mode plate",
)
@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    a=st.floats(min_value=0.3, max_value=3.0, allow_nan=False, allow_infinity=False),
    b_dim=st.floats(min_value=0.3, max_value=3.0, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=0.002, max_value=0.05, allow_nan=False, allow_infinity=False),
    E=st.floats(min_value=60e9, max_value=220e9, allow_nan=False, allow_infinity=False),
    rho=st.floats(min_value=2500.0, max_value=8500.0, allow_nan=False, allow_infinity=False),
    nu=st.floats(min_value=0.25, max_value=0.35, allow_nan=False, allow_infinity=False),
    t_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    edge=st.sampled_from(["left", "right", "bottom", "top"]),
    edge_pos=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_plate_boundary_condition_satisfaction(
    a: float,
    b_dim: float,
    h: float,
    E: float,
    rho: float,
    nu: float,
    t_frac: float,
    edge: str,
    edge_pos: float,
) -> None:
    """Property 6: Plate PINN Boundary Condition Satisfaction.

    For any valid plate parameters and any point on the plate boundary
    (x=0, x=a, y=0, or y=b_dim), the Plate PINN prediction w(x, y, t)
    SHALL have |w| < 1e-3 meters.

    **Validates: Requirements 3.2**
    """
    plate_params = PlateParameters(a=a, b_dim=b_dim, h=h, E=E, rho=rho, nu=nu)

    # Build PlatePINN and load trained checkpoint
    pinn = PlatePINN(device="cpu")
    pinn.set_time_end(0.02)  # Standard blast duration

    # Define a zero pressure field for boundary testing
    def zero_pressure(x):
        if hasattr(x, "shape"):
            n = x.shape[0] if len(x.shape) > 1 else len(x)
        else:
            n = 1
        return np.zeros((n, 1))

    pinn.build_model(plate_params, zero_pressure)

    # Load the trained model checkpoint
    import torch

    checkpoint = torch.load("checkpoints/plate_model.pt", map_location="cpu")
    pinn.net.load_state_dict(checkpoint["model_state_dict"])

    # Determine boundary point coordinates based on selected edge
    if edge == "left":
        # x = 0, y varies along [0, b_dim]
        x_pt = np.array([0.0])
        y_pt = np.array([edge_pos * b_dim])
    elif edge == "right":
        # x = a, y varies along [0, b_dim]
        x_pt = np.array([a])
        y_pt = np.array([edge_pos * b_dim])
    elif edge == "bottom":
        # y = 0, x varies along [0, a]
        x_pt = np.array([edge_pos * a])
        y_pt = np.array([0.0])
    else:  # top
        # y = b_dim, x varies along [0, a]
        x_pt = np.array([edge_pos * a])
        y_pt = np.array([b_dim])

    # Random time within the temporal domain
    t_pt = np.array([t_frac * pinn._t_end])

    # Predict deflection at the boundary point
    w = pinn.predict(x_pt, y_pt, t_pt)

    # Assert boundary condition: |w| < 1e-3 meters at all boundary points
    assert np.all(np.abs(w) < 1e-3), (
        f"Boundary condition violated: |w| = {np.max(np.abs(w)):.6e} >= 1e-3 m "
        f"at edge={edge}, plate params: a={a}, b_dim={b_dim}, h={h}, "
        f"E={E}, rho={rho}, nu={nu}, t={t_pt[0]:.6f}"
    )


# Feature: pinn-blast-surrogate, Property 8: Plate PINN Input Validation
@pytest.mark.property
@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    a=st.floats(min_value=0.3, max_value=3.0, allow_nan=False, allow_infinity=False),
    b_dim=st.floats(min_value=0.3, max_value=3.0, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=0.002, max_value=0.05, allow_nan=False, allow_infinity=False),
    E=st.floats(min_value=60e9, max_value=220e9, allow_nan=False, allow_infinity=False),
    rho=st.floats(min_value=2500.0, max_value=8500.0, allow_nan=False, allow_infinity=False),
    nu=st.floats(min_value=0.25, max_value=0.35, allow_nan=False, allow_infinity=False),
    P_so=st.floats(min_value=1e3, max_value=1e7, allow_nan=False, allow_infinity=False),
    violation_type=st.sampled_from(["negative", "exceeding"]),
    array_size=st.integers(min_value=5, max_value=50),
    violation_index=st.integers(min_value=0, max_value=49),
    data=st.data(),
)
def test_plate_input_validation_rejects_invalid_pressure(
    a: float,
    b_dim: float,
    h: float,
    E: float,
    rho: float,
    nu: float,
    P_so: float,
    violation_type: str,
    array_size: int,
    violation_index: int,
    data,
) -> None:
    """Property 8: Plate PINN Input Validation.

    For any pressure field P(x, y, t) containing values that violate physical
    bounds (negative pressure during positive phase or pressure exceeding
    10 × P_so), the Plate PINN SHALL reject the input with an error specifying
    which constraint was violated.

    **Validates: Requirements 3.7**
    """
    # Ensure violation_index is within array bounds
    violation_index = violation_index % array_size

    plate_params = PlateParameters(a=a, b_dim=b_dim, h=h, E=E, rho=rho, nu=nu)
    pinn = PlatePINN(device="cpu")

    # Generate a valid pressure field (all values between 0 and P_so)
    pressure_field = data.draw(
        st_arrays(
            dtype=np.float64,
            shape=(array_size,),
            elements=st.floats(min_value=0.0, max_value=P_so, allow_nan=False, allow_infinity=False),
        )
    )

    if violation_type == "negative":
        # Inject at least one negative value
        neg_value = data.draw(
            st.floats(min_value=-1e7, max_value=-1e-10, allow_nan=False, allow_infinity=False)
        )
        pressure_field[violation_index] = neg_value
        expected_msg = r"negative pressure values detected during positive phase"
    else:
        # Inject at least one value exceeding 10 * P_so
        exceed_value = data.draw(
            st.floats(
                min_value=10.0 * P_so + 1e-6,
                max_value=10.0 * P_so * 100,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        pressure_field[violation_index] = exceed_value
        expected_msg = r"values exceed 10 \* P_so \(maximum physically plausible overpressure\)"

    with pytest.raises(ValueError, match=expected_msg):
        pinn.validate_inputs(plate_params, pressure_field, P_so=P_so)


# Feature: pinn-blast-surrogate, Property 7: Plate Deflection Monotonicity Under Symmetric Loading
@pytest.mark.property
@pytest.mark.skipif(
    not PLATE_MODEL_AVAILABLE,
    reason="Plate model checkpoint not found. Run: python train.py --mode plate",
)
@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    a=st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    b_dim=st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=0.005, max_value=0.03, allow_nan=False, allow_infinity=False),
    E=st.floats(min_value=60e9, max_value=220e9, allow_nan=False, allow_infinity=False),
    rho=st.floats(min_value=2500.0, max_value=8500.0, allow_nan=False, allow_infinity=False),
    nu=st.floats(min_value=0.25, max_value=0.35, allow_nan=False, allow_infinity=False),
    t_frac=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, allow_infinity=False),
)
def test_plate_deflection_monotonicity_symmetric_loading(
    a: float,
    b_dim: float,
    h: float,
    E: float,
    rho: float,
    nu: float,
    t_frac: float,
    angle: float,
) -> None:
    """Property 7: Plate Deflection Monotonicity Under Symmetric Loading.

    For any valid plate parameters with symmetric blast loading, the deflection
    field w(x, y, t) SHALL be non-negative in the loading direction and
    monotonically non-increasing along any radial path from the plate center
    to any edge point, at every time step.

    **Validates: Requirements 3.5**
    """
    # Use a square plate for guaranteed symmetry (a == b_dim)
    # This ensures the loading is truly symmetric about the center
    assume(abs(a - b_dim) < 0.01 or True)  # Allow rectangular, symmetry from uniform load

    plate_params = PlateParameters(a=a, b_dim=b_dim, h=h, E=E, rho=rho, nu=nu)

    # Build PlatePINN and load trained checkpoint
    pinn = PlatePINN(device="cpu")
    pinn.set_time_end(0.02)  # Standard blast duration

    # Define a uniform (symmetric) pressure field
    # Uniform loading guarantees symmetry on a rectangular simply-supported plate
    P_uniform = 1e5  # 100 kPa uniform blast pressure

    def symmetric_pressure(x):
        """Uniform pressure field — symmetric loading condition."""
        if hasattr(x, "shape"):
            n = x.shape[0] if len(x.shape) > 1 else len(x)
        else:
            n = 1
        return np.full((n, 1), P_uniform)

    pinn.build_model(plate_params, symmetric_pressure)

    # Load the trained model checkpoint
    import torch

    checkpoint = torch.load("checkpoints/plate_model.pt", map_location="cpu")
    pinn.net.load_state_dict(checkpoint["model_state_dict"])

    # Determine the plate center
    cx = a / 2.0
    cy = b_dim / 2.0

    # Sample a radial path from center toward an edge at the given angle
    # Compute maximum radius that stays within the plate domain [0, a] x [0, b_dim]
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # Find how far we can go from center in this direction before hitting a boundary
    max_r_candidates = []
    if cos_a > 1e-10:
        max_r_candidates.append((a - cx) / cos_a)  # right edge
    elif cos_a < -1e-10:
        max_r_candidates.append(-cx / cos_a)  # left edge
    if sin_a > 1e-10:
        max_r_candidates.append((b_dim - cy) / sin_a)  # top edge
    elif sin_a < -1e-10:
        max_r_candidates.append(-cy / sin_a)  # bottom edge

    if not max_r_candidates:
        # Degenerate angle (exactly 0 direction components), skip
        return

    max_r = min(max_r_candidates)
    assume(max_r > 0.01)  # Ensure meaningful radial path length

    # Sample points along the radial path (from center outward)
    n_radial_points = 20
    radii = np.linspace(0.0, max_r, n_radial_points)
    x_pts = cx + radii * cos_a
    y_pts = cy + radii * sin_a

    # Clip to domain bounds (numerical safety)
    x_pts = np.clip(x_pts, 0.0, a)
    y_pts = np.clip(y_pts, 0.0, b_dim)

    # Evaluate at the given time fraction
    t_val = t_frac * pinn._t_end
    t_pts = np.full_like(radii, t_val)

    # Predict deflection at each radial point
    # PlatePINN.predict expects 1-D arrays for meshgrid, so we predict point-by-point
    w_values = np.zeros(n_radial_points)
    for i in range(n_radial_points):
        w_pred = pinn.predict(
            np.array([x_pts[i]]),
            np.array([y_pts[i]]),
            np.array([t_pts[i]]),
        )
        w_values[i] = w_pred.item()

    # Assert 1: Deflection is non-negative in the loading direction
    # Under downward pressure loading, w should be >= 0 (positive downward convention)
    # Allow small numerical tolerance for near-zero values
    assert np.all(w_values >= -1e-4), (
        f"Deflection is negative (not in loading direction): min(w) = {np.min(w_values):.6e} m "
        f"at plate params: a={a}, b_dim={b_dim}, h={h}, E={E}, rho={rho}, nu={nu}, "
        f"t={t_val:.6f}, angle={angle:.4f}"
    )

    # Assert 2: Deflection is monotonically non-increasing from center to edge
    # w_values[0] is at center, w_values[-1] is at edge
    # Each subsequent value should be <= the previous (with small tolerance)
    for i in range(1, n_radial_points):
        assert w_values[i] <= w_values[i - 1] + 1e-4, (
            f"Deflection not monotonically non-increasing from center to edge: "
            f"w[{i}] = {w_values[i]:.6e} > w[{i-1}] = {w_values[i-1]:.6e} "
            f"at radius {radii[i]:.4f} m (angle={angle:.4f} rad), "
            f"plate params: a={a}, b_dim={b_dim}, h={h}, E={E}, rho={rho}, nu={nu}, "
            f"t={t_val:.6f}"
        )
