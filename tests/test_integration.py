"""Integration tests for end-to-end PINN Blast Surrogate pipeline.

Tests forward accuracy, Kingery-Bulmash model accuracy, and forward-inverse
round-trip consistency. Model-dependent tests skip with informative messages
when trained checkpoints are unavailable.

Validates: Requirements 1.5, 1.6, 2.1, 8.6
"""

import os

import numpy as np
import pytest

from src.data_gen import DataGenerator, KingeryBulmashModel
from src.models import BlastParameters

# Checkpoint paths
CHECKPOINT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints"
)
FORWARD_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "forward_model.pt")
INVERSE_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "inverse_model.pt")

# Check model availability
_forward_model_available = os.path.isfile(FORWARD_CHECKPOINT)
_inverse_model_available = os.path.isfile(INVERSE_CHECKPOINT)


@pytest.mark.integration
@pytest.mark.skipif(
    not _forward_model_available,
    reason=(
        f"Forward model checkpoint not found at {FORWARD_CHECKPOINT}. "
        "Run: python train.py --mode forward"
    ),
)
def test_forward_nrmse_vs_analytical():
    """Verify forward PINN achieves NRMSE < 2% against analytical Friedlander.

    For a sample of parameter combinations (W, R, b), loads the trained forward
    PINN, predicts P(t), and compares against the analytical Friedlander solution
    P_so * (1 - t/t_plus) * exp(-b * t/t_plus).

    Validates: Requirements 1.5
    """
    from src.blast_pinn import ForwardBlastPINN

    kb = KingeryBulmashModel()
    data_gen = DataGenerator()

    # Sample parameter combinations spanning the valid ranges
    test_cases = [
        (5.0, 5.0, 1.0),
        (50.0, 10.0, 2.0),
        (100.0, 20.0, 1.5),
        (200.0, 30.0, 3.0),
        (500.0, 50.0, 0.5),
        (10.0, 15.0, 4.0),
        (1.0, 1.0, 0.1),
        (1000.0, 100.0, 10.0),
    ]

    nrmse_values = []

    for W, R, b in test_cases:
        # Build and load trained forward PINN
        pinn = ForwardBlastPINN(device="cpu")
        pinn.build_model(W, R, b)

        # Load checkpoint weights
        import torch

        checkpoint = torch.load(FORWARD_CHECKPOINT, map_location="cpu")
        pinn.model.net.load_state_dict(checkpoint["model_state_dict"])

        # Get blast parameters for analytical comparison
        Z = R / (W ** (1.0 / 3.0))
        params = kb.compute_blast_params(Z)
        # Override b with the test value
        params = BlastParameters(
            W=W, R=R, Z=Z, P_so=params.P_so, t_plus=params.t_plus, b=b,
            impulse=params.impulse,
        )

        # Generate analytical reference
        t_array, P_analytical = data_gen.generate_friedlander_waveform(params, n_timesteps=200)

        # Predict with PINN
        P_predicted = pinn.predict(t_array)

        # Compute NRMSE: RMSE / (max - min) of analytical
        rmse = np.sqrt(np.mean((P_predicted - P_analytical) ** 2))
        P_range = np.max(P_analytical) - np.min(P_analytical)
        if P_range > 0:
            nrmse = rmse / P_range
        else:
            nrmse = 0.0

        nrmse_values.append(nrmse)

    # Assert NRMSE < 2% for all test cases
    for i, (nrmse, (W, R, b)) in enumerate(zip(nrmse_values, test_cases)):
        assert nrmse < 0.02, (
            f"NRMSE = {nrmse:.4f} (>{0.02}) for W={W}, R={R}, b={b}"
        )


@pytest.mark.integration
def test_kb_peak_overpressure_accuracy():
    """Verify KB model peak overpressure predictions are self-consistent.

    For Z values sampled from [0.5, 40], computes P_so from the KB model,
    then verifies that the forward computation of Z → P_so and the inverse
    computation P_so → W (given R) are consistent within 10%.

    This tests the data generation / KB model accuracy and doesn't need a
    trained PINN model.

    Validates: Requirements 1.6
    """
    kb = KingeryBulmashModel()

    # Sample Z values spanning [0.5, 40]
    Z_values = np.linspace(0.5, 40.0, 50)

    for Z in Z_values:
        # Compute P_so from the KB model
        P_so = kb.compute_P_so(Z)

        # Verify P_so is positive and physically reasonable
        assert P_so > 0, f"P_so must be positive, got {P_so} at Z={Z}"

        # For a reference W=1 kg, R = Z * W^(1/3) = Z
        R = Z  # since W = 1.0 kg

        # Invert P_so back to W using the KB model
        W_recovered = kb.invert_P_so_to_W(P_so, R)

        # The recovered W should be close to 1.0 kg (the reference)
        relative_error = abs(W_recovered - 1.0) / 1.0
        assert relative_error < 0.10, (
            f"KB round-trip error {relative_error:.4f} (>10%) at Z={Z:.2f}: "
            f"P_so={P_so:.2f} Pa, W_recovered={W_recovered:.4f} kg (expected 1.0)"
        )

    # Also verify monotonicity: P_so should decrease with increasing Z
    P_so_values = [kb.compute_P_so(Z) for Z in Z_values]
    for i in range(len(P_so_values) - 1):
        assert P_so_values[i] > P_so_values[i + 1], (
            f"P_so not monotonically decreasing: "
            f"P_so({Z_values[i]:.2f})={P_so_values[i]:.2f} <= "
            f"P_so({Z_values[i+1]:.2f})={P_so_values[i+1]:.2f}"
        )


@pytest.mark.integration
@pytest.mark.skipif(
    not (_forward_model_available and _inverse_model_available),
    reason=(
        f"Model checkpoints not found. Forward: {FORWARD_CHECKPOINT}, "
        f"Inverse: {INVERSE_CHECKPOINT}. "
        "Run: python train.py --mode all"
    ),
)
def test_forward_inverse_roundtrip():
    """Verify forward→inverse pipeline recovers W within 10% for 90% of cases.

    For several (W, R) combinations, generates analytical forward waveform data,
    adds noise, then runs inverse recovery. Asserts recovered W is within 10%
    of true W for at least 90% of cases.

    Validates: Requirements 2.1, 8.6
    """
    from src.inverse_solver import InverseBlastPINN

    kb = KingeryBulmashModel()
    data_gen = DataGenerator()

    # Test parameter combinations spanning the valid range
    # Filter to ensure Z stays within [0.5, 40] for KB inversion
    test_cases = []
    W_values = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0]
    R_values = [3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 80.0]

    for W in W_values:
        for R in R_values:
            Z = R / (W ** (1.0 / 3.0))
            if 0.5 <= Z <= 40.0:
                test_cases.append((W, R))

    # Limit to a manageable number of test cases
    if len(test_cases) > 20:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(test_cases), size=20, replace=False)
        test_cases = [test_cases[i] for i in indices]

    n_within_tolerance = 0
    n_total = len(test_cases)
    results = []

    for W_true, R in test_cases:
        Z = R / (W_true ** (1.0 / 3.0))
        params = kb.compute_blast_params(Z)

        # Create blast params with the true W and R
        blast_params = BlastParameters(
            W=W_true, R=R, Z=Z,
            P_so=params.P_so, t_plus=params.t_plus,
            b=params.b, impulse=params.impulse,
        )

        # Generate noisy sensor data (10 sensors, 10 samples each, 10 dB SNR)
        sensor_data = data_gen.generate_sensor_data(
            blast_params, n_sensors=8, n_samples_per_sensor=15, snr_db=10.0
        )

        # Run inverse recovery
        try:
            inverse_pinn = InverseBlastPINN(device="cpu")
            result = inverse_pinn.recover_charge_weight(
                sensor_data, R, max_iterations=5000
            )
            W_estimated = result["W_estimated"]
            relative_error = abs(W_estimated - W_true) / W_true

            results.append({
                "W_true": W_true,
                "R": R,
                "W_estimated": W_estimated,
                "relative_error": relative_error,
            })

            if relative_error < 0.10:
                n_within_tolerance += 1

        except (ValueError, RuntimeError) as e:
            # Count failures as outside tolerance
            results.append({
                "W_true": W_true,
                "R": R,
                "W_estimated": None,
                "relative_error": float("inf"),
                "error": str(e),
            })

    # Assert at least 90% of cases recover W within 10%
    success_rate = n_within_tolerance / n_total if n_total > 0 else 0.0
    assert success_rate >= 0.90, (
        f"Round-trip success rate {success_rate:.1%} < 90%. "
        f"{n_within_tolerance}/{n_total} cases within 10% tolerance. "
        f"Details: {results}"
    )
