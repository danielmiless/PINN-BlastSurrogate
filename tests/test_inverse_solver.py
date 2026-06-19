"""Unit tests for InverseBlastPINN class.

Tests validate sensor data filtering, class initialization, model construction,
and the recovery pipeline interface.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data_gen import KingeryBulmashModel
from src.inverse_solver import InverseBlastPINN


class TestInverseBlastPINNInit:
    """Tests for InverseBlastPINN initialization."""

    def test_default_initialization(self):
        """Test default parameter initialization."""
        pinn = InverseBlastPINN()
        assert pinn.P_so_var.item() == 1e5
        assert pinn.b_var.item() == 1.5
        assert pinn.P_so_var.requires_grad is True
        assert pinn.b_var.requires_grad is True

    def test_custom_initialization(self):
        """Test custom parameter initialization within bounds."""
        pinn = InverseBlastPINN(P_so_init=5e4, b_init=2.0)
        assert pinn.P_so_var.item() == 5e4
        assert pinn.b_var.item() == 2.0

    def test_P_so_clamped_to_lower_bound(self):
        """P_so_init below 1e3 should be clamped to 1e3."""
        pinn = InverseBlastPINN(P_so_init=0.5)
        assert pinn.P_so_var.item() == 1e3

    def test_P_so_clamped_to_upper_bound(self):
        """P_so_init above 1e8 should be clamped to 1e8."""
        pinn = InverseBlastPINN(P_so_init=1e10)
        assert pinn.P_so_var.item() == 1e8

    def test_b_clamped_to_lower_bound(self):
        """b_init below 0.1 should be clamped to 0.1."""
        pinn = InverseBlastPINN(b_init=0.01)
        assert pinn.b_var.item() == pytest.approx(0.1)

    def test_b_clamped_to_upper_bound(self):
        """b_init above 10.0 should be clamped to 10.0."""
        pinn = InverseBlastPINN(b_init=20.0)
        assert pinn.b_var.item() == 10.0

    def test_layer_sizes_stored(self):
        """Custom layer sizes are stored correctly."""
        sizes = [1, 32, 32, 1]
        pinn = InverseBlastPINN(layer_sizes=sizes)
        assert pinn.layer_sizes == sizes

    def test_kb_model_available(self):
        """Kingery-Bulmash model is initialized."""
        pinn = InverseBlastPINN()
        assert isinstance(pinn.kb_model, KingeryBulmashModel)


class TestValidateSensorData:
    """Tests for validate_sensor_data method."""

    @pytest.fixture
    def pinn(self):
        return InverseBlastPINN(device="cpu")

    def test_all_valid_2d_data(self, pinn):
        """All valid readings in 2D format pass through unchanged."""
        data = np.array([
            [0.001, 50000.0],
            [0.002, 40000.0],
            [0.003, 30000.0],
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 0
        assert valid.shape == (3, 2)
        np.testing.assert_array_equal(valid, data)

    def test_all_valid_3d_data(self, pinn):
        """3D sensor data is flattened correctly."""
        data = np.array([
            [[0.001, 50000.0], [0.002, 40000.0]],
            [[0.001, 45000.0], [0.002, 35000.0]],
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 0
        assert valid.shape == (4, 2)

    def test_negative_pressure_excluded(self, pinn):
        """Negative pressure readings are excluded."""
        data = np.array([
            [0.001, 50000.0],
            [0.002, -100.0],    # invalid
            [0.003, 30000.0],
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 1
        assert valid.shape == (2, 2)
        assert np.all(valid[:, 1] >= 0)

    def test_exceeding_kb_max_excluded(self, pinn):
        """Pressure exceeding KB maximum for Z=0.5 is excluded."""
        P_max = pinn.kb_model.compute_P_so(0.5)
        data = np.array([
            [0.001, P_max + 1000.0],  # invalid: exceeds max
            [0.002, 30000.0],         # valid
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 1
        assert valid.shape == (1, 2)
        assert valid[0, 1] == 30000.0

    def test_both_invalid_types(self, pinn):
        """Both negative and exceeding-max readings are excluded."""
        P_max = pinn.kb_model.compute_P_so(0.5)
        data = np.array([
            [0.001, -500.0],          # invalid: negative
            [0.002, P_max + 5000.0],  # invalid: exceeds max
            [0.003, 50000.0],         # valid
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 2
        assert valid.shape == (1, 2)

    def test_all_invalid_raises_valueerror(self, pinn):
        """ValueError raised when all readings are physically invalid."""
        data = np.array([
            [0.001, -100.0],
            [0.002, -200.0],
            [0.003, -50.0],
        ])
        with pytest.raises(ValueError, match="All 3 sensor readings were excluded"):
            pinn.validate_sensor_data(data, R=5.0)

    def test_error_message_format(self, pinn):
        """Error message includes count and 'Cannot proceed'."""
        data = np.array([
            [0.001, -100.0],
            [0.002, -200.0],
        ])
        with pytest.raises(ValueError) as exc_info:
            pinn.validate_sensor_data(data, R=5.0)
        msg = str(exc_info.value)
        assert "All 2 sensor readings" in msg
        assert "Cannot proceed" in msg

    def test_zero_pressure_is_valid(self, pinn):
        """Zero pressure (P=0 at t=t_plus) is valid."""
        data = np.array([
            [0.001, 50000.0],
            [0.005, 0.0],      # valid: zero pressure at end of positive phase
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 0
        assert valid.shape == (2, 2)

    def test_pressure_exactly_at_kb_max_is_valid(self, pinn):
        """Pressure exactly at KB maximum for Z=0.5 is valid (not excluded)."""
        P_max = pinn.kb_model.compute_P_so(0.5)
        data = np.array([
            [0.001, P_max],    # valid: exactly at max
            [0.002, 30000.0],
        ])
        valid, n_excluded = pinn.validate_sensor_data(data, R=5.0)
        assert n_excluded == 0


class TestBuildModel:
    """Tests for build_model method."""

    def test_returns_dde_model(self):
        """build_model returns a DeepXDE Model instance."""
        import deepxde as dde

        pinn = InverseBlastPINN(device="cpu")
        data = np.array([
            [0.001, 80000.0],
            [0.002, 60000.0],
            [0.003, 40000.0],
        ])
        model = pinn.build_model(data, R=5.0)
        assert isinstance(model, dde.Model)

    def test_model_stored_on_instance(self):
        """build_model stores model on the instance."""
        pinn = InverseBlastPINN(device="cpu")
        data = np.array([
            [0.001, 80000.0],
            [0.002, 60000.0],
        ])
        pinn.build_model(data, R=5.0)
        assert pinn.model is not None


class TestRecoverChargeWeight:
    """Tests for recover_charge_weight method."""

    def test_returns_required_keys(self):
        """Result dict contains all required keys."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, 110000.0],
            [0.0003, 90000.0],
            [0.0004, 70000.0],
            [0.0005, 50000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        required_keys = [
            "W_estimated",
            "P_so_inferred",
            "b_inferred",
            "final_loss",
            "excluded_readings",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_result_values_are_numeric(self):
        """All result values are numeric (float or int)."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, 110000.0],
            [0.0003, 90000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        for key, value in result.items():
            assert isinstance(value, (int, float)), f"{key} is not numeric: {type(value)}"

    def test_excluded_readings_counted(self):
        """Invalid readings are excluded and counted correctly."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, -100.0],     # invalid
            [0.0003, 90000.0],
            [0.0004, 70000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        assert result["excluded_readings"] == 1

    def test_all_invalid_raises_valueerror(self):
        """ValueError raised when all sensor readings are invalid."""
        pinn = InverseBlastPINN(device="cpu")
        data = np.array([
            [0.001, -100.0],
            [0.002, -200.0],
        ])
        with pytest.raises(ValueError, match="All 2 sensor readings"):
            pinn.recover_charge_weight(data, R=5.0, max_iterations=50)

    def test_W_estimated_positive(self):
        """Recovered charge weight is positive."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, 110000.0],
            [0.0003, 90000.0],
            [0.0004, 70000.0],
            [0.0005, 50000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        assert result["W_estimated"] > 0

    def test_P_so_inferred_within_bounds(self):
        """Inferred P_so is within physical bounds [1e3, 1e8]."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, 110000.0],
            [0.0003, 90000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        assert 1e3 <= result["P_so_inferred"] <= 1e8

    def test_b_inferred_within_bounds(self):
        """Inferred b is within physical bounds [0.1, 10.0]."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [0.0001, 130000.0],
            [0.0002, 110000.0],
            [0.0003, 90000.0],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        assert 0.1 <= result["b_inferred"] <= 10.0

    def test_accepts_3d_sensor_data(self):
        """3D sensor array (n_sensors, n_samples, 2) is accepted."""
        pinn = InverseBlastPINN(P_so_init=1e5, b_init=1.5, device="cpu")
        data = np.array([
            [[0.0001, 130000.0], [0.0002, 110000.0]],
            [[0.0001, 125000.0], [0.0002, 105000.0]],
        ])
        result = pinn.recover_charge_weight(data, R=5.0, max_iterations=50)
        assert "W_estimated" in result
