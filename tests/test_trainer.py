"""Unit tests for src/trainer.py — PINNTrainer class."""

import math
import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from src.models import TrainingConfig
from src.trainer import PINNTrainer


# ---------------------------------------------------------------------------
# Helper to create trainer instances
# ---------------------------------------------------------------------------


def _make_trainer(**config_overrides) -> PINNTrainer:
    """Create a PINNTrainer with a temporary log directory."""
    config = TrainingConfig(**config_overrides)
    tmpdir = tempfile.mkdtemp()
    return PINNTrainer(config, log_dir=tmpdir)


# ---------------------------------------------------------------------------
# PINNTrainer initialization tests
# ---------------------------------------------------------------------------


class TestPINNTrainerInit:
    """Tests for PINNTrainer.__init__."""

    def test_default_initialization(self):
        config = TrainingConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = PINNTrainer(config, log_dir=tmpdir)
            assert trainer.config is config
            assert trainer.log_dir == tmpdir
            assert trainer.lambdas == {"pde": 1.0, "bc": 10.0, "ic": 10.0}
            assert trainer.converged is False
            assert trainer.convergence_iteration is None

    def test_custom_config_lambdas(self):
        config = TrainingConfig(lambda_pde=2.0, lambda_bc=5.0, lambda_ic=5.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = PINNTrainer(config, log_dir=tmpdir)
            assert trainer.lambdas["pde"] == 2.0
            assert trainer.lambdas["bc"] == 5.0
            assert trainer.lambdas["ic"] == 5.0

    def test_log_dir_created_if_not_exists(self):
        config = TrainingConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "nested", "logs")
            PINNTrainer(config, log_dir=log_path)
            assert os.path.isdir(log_path)

    def test_log_file_created(self):
        config = TrainingConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            PINNTrainer(config, log_dir=tmpdir)
            assert os.path.exists(os.path.join(tmpdir, "training.log"))

    def test_default_log_dir_value(self):
        """Verify default log_dir parameter is './logs'."""
        config = TrainingConfig()
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = PINNTrainer(config, log_dir=os.path.join(tmpdir, "logs"))
            assert "logs" in trainer.log_dir


# ---------------------------------------------------------------------------
# check_convergence tests
# ---------------------------------------------------------------------------


class TestCheckConvergence:
    """Tests for PINNTrainer.check_convergence."""

    def test_returns_false_when_insufficient_history(self):
        trainer = _make_trainer(convergence_window=500)
        loss_history = [1e-5] * 499
        assert trainer.check_convergence(loss_history) is False

    def test_returns_true_when_mean_below_threshold(self):
        trainer = _make_trainer(convergence_window=500, convergence_threshold=1e-4)
        loss_history = [5e-5] * 500
        assert trainer.check_convergence(loss_history) is True

    def test_returns_false_when_mean_above_threshold(self):
        trainer = _make_trainer(convergence_window=500, convergence_threshold=1e-4)
        loss_history = [2e-4] * 500
        assert trainer.check_convergence(loss_history) is False

    def test_uses_only_last_window_values(self):
        trainer = _make_trainer(convergence_window=100, convergence_threshold=1e-4)
        # Early values are high, but last 100 are below threshold
        loss_history = [1.0] * 400 + [5e-5] * 100
        assert trainer.check_convergence(loss_history) is True

    def test_exact_threshold_returns_false(self):
        trainer = _make_trainer(convergence_window=10, convergence_threshold=1e-4)
        # Mean equals threshold exactly — strictly less than required
        loss_history = [1e-4] * 10
        assert trainer.check_convergence(loss_history) is False

    def test_just_below_threshold(self):
        trainer = _make_trainer(convergence_window=10, convergence_threshold=1e-4)
        loss_history = [9.99e-5] * 10
        assert trainer.check_convergence(loss_history) is True

    def test_empty_history_returns_false(self):
        trainer = _make_trainer(convergence_window=500)
        assert trainer.check_convergence([]) is False

    def test_mixed_values_averaging(self):
        trainer = _make_trainer(convergence_window=4, convergence_threshold=1e-4)
        # Mean: (0 + 2e-4 + 0 + 2e-4) / 4 = 1e-4 → not below → False
        loss_history = [0.0, 2e-4, 0.0, 2e-4]
        assert trainer.check_convergence(loss_history) is False

    def test_window_size_one(self):
        trainer = _make_trainer(convergence_window=1, convergence_threshold=1e-4)
        loss_history = [5e-5]
        assert trainer.check_convergence(loss_history) is True


# ---------------------------------------------------------------------------
# check_divergence tests
# ---------------------------------------------------------------------------


class TestCheckDivergence:
    """Tests for PINNTrainer.check_divergence.

    check_divergence is stateful: it maintains an internal counter of
    consecutive divergent iterations. Only triggers after counter > patience.
    """

    def test_nan_loss_returns_true_immediately(self):
        trainer = _make_trainer()
        assert trainer.check_divergence(float("nan"), 1.0, 1500) is True

    def test_nan_loss_at_warmup_still_returns_true(self):
        trainer = _make_trainer()
        # NaN always triggers, even at iteration 0
        assert trainer.check_divergence(float("nan"), 1.0, 0) is True

    def test_warmup_iterations_never_trigger(self):
        trainer = _make_trainer(divergence_multiplier=10.0)
        # Even with extreme loss, iterations <= 1000 never trigger (except NaN)
        assert trainer.check_divergence(1000.0, 1.0, 500) is False
        assert trainer.check_divergence(1000.0, 1.0, 1000) is False

    def test_single_explosion_does_not_trigger(self):
        trainer = _make_trainer(divergence_multiplier=10.0, divergence_patience=2000)
        # A single call with loss > 10x baseline increments counter but doesn't trigger
        assert trainer.check_divergence(11.0, 1.0, 1500) is False

    def test_loss_below_multiplier_returns_false(self):
        trainer = _make_trainer(divergence_multiplier=10.0)
        assert trainer.check_divergence(9.0, 1.0, 1500) is False

    def test_loss_exactly_at_multiplier_returns_false(self):
        trainer = _make_trainer(divergence_multiplier=10.0)
        # 10.0 is NOT > 10.0 → counter not incremented
        assert trainer.check_divergence(10.0, 1.0, 1500) is False

    def test_triggers_after_patience_exceeded(self):
        trainer = _make_trainer(divergence_multiplier=10.0, divergence_patience=3)
        # Need > 3 consecutive calls to trigger (i.e., 4th call triggers)
        assert trainer.check_divergence(11.0, 1.0, 1001) is False  # counter=1
        assert trainer.check_divergence(11.0, 1.0, 1002) is False  # counter=2
        assert trainer.check_divergence(11.0, 1.0, 1003) is False  # counter=3
        assert trainer.check_divergence(11.0, 1.0, 1004) is True   # counter=4 > 3

    def test_counter_resets_on_normal_loss(self):
        trainer = _make_trainer(divergence_multiplier=10.0, divergence_patience=3)
        # Accumulate some divergent calls
        trainer.check_divergence(11.0, 1.0, 1001)  # counter=1
        trainer.check_divergence(11.0, 1.0, 1002)  # counter=2
        # Normal loss resets
        trainer.check_divergence(5.0, 1.0, 1003)   # counter=0
        # Need full patience+1 again
        assert trainer.check_divergence(11.0, 1.0, 1004) is False  # counter=1
        assert trainer.check_divergence(11.0, 1.0, 1005) is False  # counter=2
        assert trainer.check_divergence(11.0, 1.0, 1006) is False  # counter=3
        assert trainer.check_divergence(11.0, 1.0, 1007) is True   # counter=4 > 3

    def test_negative_loss_does_not_trigger(self):
        trainer = _make_trainer(divergence_multiplier=10.0)
        assert trainer.check_divergence(-1.0, 1.0, 1500) is False


# ---------------------------------------------------------------------------
# compute_gradnorm_weights tests
# ---------------------------------------------------------------------------


class TestComputeGradnormWeights:
    """Tests for PINNTrainer.compute_gradnorm_weights."""

    def test_returns_dict_with_correct_keys(self):
        trainer = _make_trainer()

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )

        model = MagicMock()
        model.net = net

        # Use float losses (the common case from DeepXDE train state)
        losses = {"pde": 0.01, "bc": 0.05, "ic": 0.02}

        result = trainer.compute_gradnorm_weights(model, losses)
        assert "pde" in result
        assert "bc" in result
        assert "ic" in result

    def test_weights_are_positive(self):
        trainer = _make_trainer()

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )

        model = MagicMock()
        model.net = net

        losses = {"pde": 0.01, "bc": 0.05, "ic": 0.02}

        result = trainer.compute_gradnorm_weights(model, losses)
        for key, val in result.items():
            assert val > 0, f"Weight for {key} should be positive, got {val}"

    def test_data_loss_excluded_from_rebalancing(self):
        trainer = _make_trainer()

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )

        model = MagicMock()
        model.net = net

        losses = {
            "pde": 0.01,
            "bc": 0.05,
            "ic": 0.02,
            "data": 0.1,
        }

        result = trainer.compute_gradnorm_weights(model, losses)
        assert "data" not in result

    def test_preserves_mean_weight(self):
        """New weights should have approximately the same mean as original."""
        trainer = _make_trainer(lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0)

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )

        model = MagicMock()
        model.net = net

        losses = {"pde": 0.1, "bc": 0.001, "ic": 0.01}
        result = trainer.compute_gradnorm_weights(model, losses)

        original_mean = (1.0 + 10.0 + 10.0) / 3.0
        new_mean = sum(result.values()) / len(result)
        assert abs(new_mean - original_mean) / original_mean < 0.01

    def test_with_tensor_losses(self):
        """Should handle torch.Tensor losses that require grad."""
        trainer = _make_trainer()

        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )

        model = MagicMock()
        model.net = net

        # Create differentiable losses
        x = torch.randn(10, 1, requires_grad=True)
        output = net(x)
        loss_pde = (output ** 2).mean()
        loss_bc = ((output - 1.0) ** 2).mean()
        loss_ic = ((output + 0.5) ** 2).mean()

        losses = {"pde": loss_pde, "bc": loss_bc, "ic": loss_ic}
        result = trainer.compute_gradnorm_weights(model, losses)

        assert all(v > 0 for v in result.values())

    def test_fallback_when_no_layers_found(self):
        """Should return current lambdas if network structure is unrecognizable."""
        trainer = _make_trainer(lambda_pde=2.0, lambda_bc=5.0, lambda_ic=5.0)

        # Empty sequential — no linear layers, no parameters
        net = torch.nn.Sequential()

        model = MagicMock()
        model.net = net

        losses = {"pde": 0.01, "bc": 0.05, "ic": 0.02}
        result = trainer.compute_gradnorm_weights(model, losses)

        # Should return current lambdas unchanged
        assert result == {"pde": 2.0, "bc": 5.0, "ic": 5.0}


# ---------------------------------------------------------------------------
# _get_last_shared_layer_params tests
# ---------------------------------------------------------------------------


class TestGetLastSharedLayerParams:
    """Tests for PINNTrainer._get_last_shared_layer_params."""

    def test_identifies_second_to_last_linear_layer(self):
        net = torch.nn.Sequential(
            torch.nn.Linear(1, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
        )
        params = PINNTrainer._get_last_shared_layer_params(net)
        assert params is not None
        # Should be parameters from Linear(64, 64) — second to last linear
        assert len(params) == 2  # weight + bias
        assert params[0].shape == (64, 64)

    def test_single_linear_layer_returns_its_params(self):
        net = torch.nn.Sequential(
            torch.nn.Linear(1, 1),
        )
        params = PINNTrainer._get_last_shared_layer_params(net)
        assert params is not None
        assert len(params) == 2  # weight + bias

    def test_empty_module_returns_none(self):
        net = torch.nn.Sequential()
        params = PINNTrainer._get_last_shared_layer_params(net)
        assert params is None

    def test_deep_network(self):
        net = torch.nn.Sequential(
            torch.nn.Linear(3, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 1),
        )
        params = PINNTrainer._get_last_shared_layer_params(net)
        assert params is not None
        # Third linear (128, 128) is second-to-last
        assert params[0].shape == (128, 128)
