"""Unit tests for src/models.py — core data models and dataclasses."""

import numpy as np
import pytest
import torch

from src.models import (
    BlastParameters,
    ForwardResult,
    ForwardTrainingData,
    InverseResult,
    InverseTrainingData,
    ModelCheckpoint,
    PlateParameters,
    PlateResult,
    PlateTrainingData,
    TrainingConfig,
)


# ---------------------------------------------------------------------------
# BlastParameters tests
# ---------------------------------------------------------------------------


class TestBlastParameters:
    """Tests for BlastParameters dataclass."""

    def _make_valid(self, **overrides) -> BlastParameters:
        defaults = dict(W=100, R=10, Z=2.15, P_so=1e5, t_plus=0.01, b=1.5, impulse=500)
        defaults.update(overrides)
        return BlastParameters(**defaults)

    def test_valid_params_pass_validation(self):
        bp = self._make_valid()
        bp.validate()  # Should not raise

    def test_scaled_distance_property(self):
        bp = self._make_valid(W=27, R=9)
        expected = 9.0 / (27.0 ** (1.0 / 3.0))  # 9 / 3 = 3.0
        assert abs(bp.scaled_distance - expected) < 1e-10

    def test_scaled_distance_cube_root(self):
        bp = self._make_valid(W=8, R=4)
        # W^(1/3) = 2, so Z = 4/2 = 2.0
        assert abs(bp.scaled_distance - 2.0) < 1e-10

    @pytest.mark.parametrize(
        "param,value,min_val,max_val",
        [
            ("W", 0.5, 1.0, 1000.0),
            ("W", 1001, 1.0, 1000.0),
            ("R", 0.5, 1.0, 100.0),
            ("R", 101, 1.0, 100.0),
            ("b", 0.05, 0.1, 10.0),
            ("b", 11.0, 0.1, 10.0),
            ("Z", 0.01, 0.05, 40.0),
            ("Z", 41.0, 0.05, 40.0),
        ],
    )
    def test_out_of_range_raises_value_error(self, param, value, min_val, max_val):
        bp = self._make_valid(**{param: value})
        with pytest.raises(ValueError) as exc_info:
            bp.validate()
        msg = str(exc_info.value)
        assert f"Parameter {param} = {value}" in msg
        assert f"[{min_val}, {max_val}]" in msg

    def test_boundary_values_pass_validation(self):
        """Test that exact boundary values are accepted."""
        bp = self._make_valid(W=1.0, R=1.0, b=0.1, Z=0.05)
        bp.validate()

        bp = self._make_valid(W=1000.0, R=100.0, b=10.0, Z=40.0)
        bp.validate()


# ---------------------------------------------------------------------------
# PlateParameters tests
# ---------------------------------------------------------------------------


class TestPlateParameters:
    """Tests for PlateParameters dataclass."""

    def _make_valid(self, **overrides) -> PlateParameters:
        defaults = dict(a=1.0, b_dim=1.0, h=0.01, E=200e9, rho=7800, nu=0.3)
        defaults.update(overrides)
        return PlateParameters(**defaults)

    def test_valid_params_pass_validation(self):
        pp = self._make_valid()
        pp.validate()  # Should not raise

    @pytest.mark.parametrize(
        "param,value,min_val,max_val",
        [
            ("a", 0.1, 0.3, 3.0),
            ("a", 3.5, 0.3, 3.0),
            ("b_dim", 0.1, 0.3, 3.0),
            ("b_dim", 3.5, 0.3, 3.0),
            ("h", 0.001, 0.002, 0.05),
            ("h", 0.06, 0.002, 0.05),
            ("E", 50e9, 60e9, 220e9),
            ("E", 230e9, 60e9, 220e9),
            ("rho", 2000, 2500.0, 8500.0),
            ("rho", 9000, 2500.0, 8500.0),
            ("nu", 0.2, 0.25, 0.35),
            ("nu", 0.4, 0.25, 0.35),
        ],
    )
    def test_out_of_range_raises_value_error(self, param, value, min_val, max_val):
        pp = self._make_valid(**{param: value})
        with pytest.raises(ValueError) as exc_info:
            pp.validate()
        msg = str(exc_info.value)
        assert f"Parameter {param} = {value}" in msg
        assert f"[{min_val}, {max_val}]" in msg

    def test_boundary_values_pass_validation(self):
        """Test that exact boundary values are accepted."""
        pp = self._make_valid(a=0.3, b_dim=0.3, h=0.002, E=60e9, rho=2500, nu=0.25)
        pp.validate()

        pp = self._make_valid(a=3.0, b_dim=3.0, h=0.05, E=220e9, rho=8500, nu=0.35)
        pp.validate()


# ---------------------------------------------------------------------------
# TrainingConfig tests
# ---------------------------------------------------------------------------


class TestTrainingConfig:
    """Tests for TrainingConfig defaults."""

    def test_default_values(self):
        tc = TrainingConfig()
        assert tc.max_iterations == 50000
        assert tc.learning_rate == 1e-3
        assert tc.lr_min == 1e-6
        assert tc.lambda_pde == 1.0
        assert tc.lambda_bc == 10.0
        assert tc.lambda_ic == 10.0
        assert tc.gradnorm_interval == 1000
        assert tc.convergence_threshold == 1e-4
        assert tc.convergence_window == 500
        assert tc.divergence_multiplier == 10.0
        assert tc.divergence_patience == 2000

    def test_custom_values(self):
        tc = TrainingConfig(max_iterations=10000, learning_rate=5e-4)
        assert tc.max_iterations == 10000
        assert tc.learning_rate == 5e-4


# ---------------------------------------------------------------------------
# Training data structure tests
# ---------------------------------------------------------------------------


class TestForwardTrainingData:
    def test_creation_with_correct_shapes(self):
        bp = BlastParameters(W=100, R=10, Z=2.15, P_so=1e5, t_plus=0.01, b=1.5, impulse=500)
        ftd = ForwardTrainingData(
            collocation_points=np.random.rand(1000, 1),
            bc_points=np.array([[0.0], [0.01]]),
            bc_values=np.array([[1e5], [0.0]]),
            blast_params=bp,
        )
        assert ftd.collocation_points.shape == (1000, 1)
        assert ftd.bc_points.shape == (2, 1)
        assert ftd.bc_values.shape == (2, 1)
        assert ftd.blast_params.W == 100


class TestInverseTrainingData:
    def test_creation(self):
        itd = InverseTrainingData(
            sensor_observations=np.random.rand(50, 2),
            standoff_distance=10.0,
            excluded_count=3,
        )
        assert itd.sensor_observations.shape == (50, 2)
        assert itd.standoff_distance == 10.0
        assert itd.excluded_count == 3


class TestPlateTrainingData:
    def test_creation_with_callable_pressure_field(self):
        pp = PlateParameters(a=1.0, b_dim=1.0, h=0.01, E=200e9, rho=7800, nu=0.3)
        pressure_fn = lambda x: np.ones((x.shape[0], 1)) * 1e5

        ptd = PlateTrainingData(
            collocation_points=np.random.rand(500, 3),
            bc_points=np.random.rand(100, 3),
            bc_values=np.zeros((100, 1)),
            ic_points=np.random.rand(50, 3),
            ic_values=np.zeros((50, 1)),
            pressure_field=pressure_fn,
            plate_params=pp,
        )
        # Verify callable works
        test_input = np.random.rand(10, 3)
        result = ptd.pressure_field(test_input)
        assert result.shape == (10, 1)


# ---------------------------------------------------------------------------
# Result dataclass tests
# ---------------------------------------------------------------------------


class TestForwardResult:
    def test_creation(self):
        fr = ForwardResult(
            t=np.linspace(0, 0.01, 200),
            P=np.ones(200) * 1e5,
            P_so=1e5,
            t_plus=0.01,
            inference_time_ms=15.0,
        )
        assert len(fr.t) == 200
        assert fr.P_so == 1e5
        assert fr.inference_time_ms == 15.0


class TestInverseResult:
    def test_creation(self):
        ir = InverseResult(
            W_estimated=95.0,
            P_so_inferred=1.1e5,
            b_inferred=1.4,
            final_loss=1e-5,
            excluded_readings=2,
            convergence_iteration=8000,
        )
        assert ir.W_estimated == 95.0
        assert ir.convergence_iteration == 8000


class TestPlateResult:
    def test_creation(self):
        pr = PlateResult(
            w_field=np.random.rand(50, 50, 100),
            max_deflection=0.005,
            x_grid=np.linspace(0, 1, 50),
            y_grid=np.linspace(0, 1, 50),
            t_array=np.linspace(0, 0.02, 100),
            inference_time_ms=85.0,
        )
        assert pr.w_field.shape == (50, 50, 100)
        assert pr.max_deflection == 0.005


# ---------------------------------------------------------------------------
# ModelCheckpoint tests
# ---------------------------------------------------------------------------


class TestModelCheckpoint:
    def test_creation_with_all_fields(self):
        tc = TrainingConfig()
        bp = BlastParameters(W=100, R=10, Z=2.15, P_so=1e5, t_plus=0.01, b=1.5, impulse=500)

        mc = ModelCheckpoint(
            model_state_dict={"layer.weight": torch.randn(64, 1)},
            optimizer_state_dict={"state": {}, "param_groups": []},
            training_config=tc,
            loss_history={"pde": [0.1, 0.01], "bc": [0.05, 0.001]},
            convergence_iteration=45000,
            blast_params=bp,
            plate_params=None,
            trainable_params=None,
            metadata={"version": "0.1.0", "timestamp": "2024-01-01"},
        )
        assert mc.convergence_iteration == 45000
        assert mc.plate_params is None
        assert mc.trainable_params is None
        assert mc.metadata["version"] == "0.1.0"
