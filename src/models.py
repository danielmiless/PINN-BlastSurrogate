"""Core data models and dataclasses for PINN Blast Surrogate.

Defines parameter containers, training data structures, model checkpoints,
and inference result types used throughout the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Physical parameter dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BlastParameters:
    """Blast wave parameters derived from charge weight and standoff distance.

    Attributes:
        W: Charge weight in kg TNT equivalent, valid range [1, 1000].
        R: Standoff distance in meters, valid range [1, 100].
        Z: Scaled distance in m/kg^(1/3), computed as R / W^(1/3).
        P_so: Peak incident overpressure in Pa.
        t_plus: Positive phase duration in seconds.
        b: Waveform decay parameter (dimensionless), valid range [0.1, 10.0].
        impulse: Positive phase impulse in Pa·s.
    """

    W: float
    R: float
    Z: float
    P_so: float
    t_plus: float
    b: float
    impulse: float

    # Validation ranges
    _W_RANGE = (1.0, 1000.0)
    _R_RANGE = (1.0, 100.0)
    _b_RANGE = (0.1, 10.0)
    _Z_RANGE = (0.05, 40.0)

    @property
    def scaled_distance(self) -> float:
        """Compute Hopkinson-Cranz scaled distance Z = R / W^(1/3)."""
        return self.R / (self.W ** (1.0 / 3.0))

    def validate(self) -> None:
        """Validate that all parameters are within physically valid ranges.

        Raises:
            ValueError: If any parameter is outside its valid range.
        """
        self._check_range("W", self.W, *self._W_RANGE)
        self._check_range("R", self.R, *self._R_RANGE)
        self._check_range("b", self.b, *self._b_RANGE)
        self._check_range("Z", self.Z, *self._Z_RANGE)

    @staticmethod
    def _check_range(name: str, value: float, min_val: float, max_val: float) -> None:
        """Check a single parameter against its valid range.

        Raises:
            ValueError: With message format specifying parameter, value, and bounds.
        """
        if value < min_val or value > max_val:
            raise ValueError(
                f"Parameter {name} = {value} is out of valid range [{min_val}, {max_val}]"
            )


@dataclass
class PlateParameters:
    """Structural plate geometry and material properties.

    Attributes:
        a: Plate length in meters, valid range [0.3, 3.0].
        b_dim: Plate width in meters, valid range [0.3, 3.0].
        h: Plate thickness in meters, valid range [0.002, 0.05].
        E: Young's modulus in Pa, valid range [60e9, 220e9].
        rho: Density in kg/m^3, valid range [2500, 8500].
        nu: Poisson's ratio, valid range [0.25, 0.35].
    """

    a: float
    b_dim: float
    h: float
    E: float
    rho: float
    nu: float

    # Validation ranges
    _a_RANGE = (0.3, 3.0)
    _b_dim_RANGE = (0.3, 3.0)
    _h_RANGE = (0.002, 0.05)
    _E_RANGE = (60e9, 220e9)
    _rho_RANGE = (2500.0, 8500.0)
    _nu_RANGE = (0.25, 0.35)

    def validate(self) -> None:
        """Validate that all plate parameters are within supported ranges.

        Raises:
            ValueError: If any parameter is outside its valid range.
        """
        self._check_range("a", self.a, *self._a_RANGE)
        self._check_range("b_dim", self.b_dim, *self._b_dim_RANGE)
        self._check_range("h", self.h, *self._h_RANGE)
        self._check_range("E", self.E, *self._E_RANGE)
        self._check_range("rho", self.rho, *self._rho_RANGE)
        self._check_range("nu", self.nu, *self._nu_RANGE)

    @staticmethod
    def _check_range(name: str, value: float, min_val: float, max_val: float) -> None:
        """Check a single parameter against its valid range.

        Raises:
            ValueError: With message format specifying parameter, value, and bounds.
        """
        if value < min_val or value > max_val:
            raise ValueError(
                f"Parameter {name} = {value} is out of valid range [{min_val}, {max_val}]"
            )


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Configuration for PINN training loop.

    Attributes:
        max_iterations: Maximum number of training iterations.
        learning_rate: Initial learning rate for Adam optimizer.
        lr_min: Minimum learning rate for cosine annealing schedule.
        lambda_pde: Weight for PDE residual loss term.
        lambda_bc: Weight for boundary condition loss term.
        lambda_ic: Weight for initial condition loss term.
        gradnorm_interval: Iterations between GradNorm rebalancing steps.
        convergence_threshold: PDE residual threshold for convergence detection.
        convergence_window: Number of recent iterations to average for convergence check.
        divergence_multiplier: Factor above baseline loss that triggers divergence.
        divergence_patience: Consecutive iterations above threshold before halting.
    """

    max_iterations: int = 50000
    learning_rate: float = 1e-3
    lr_min: float = 1e-6
    lambda_pde: float = 1.0
    lambda_bc: float = 10.0
    lambda_ic: float = 10.0
    gradnorm_interval: int = 1000
    convergence_threshold: float = 1e-4
    convergence_window: int = 500
    divergence_multiplier: float = 10.0
    divergence_patience: int = 2000


# ---------------------------------------------------------------------------
# Training data structures
# ---------------------------------------------------------------------------


@dataclass
class ForwardTrainingData:
    """Data package for forward PINN training.

    Attributes:
        collocation_points: Temporal collocation points, shape (N, 1).
        bc_points: Boundary time points [0, t_plus], shape (2, 1).
        bc_values: Boundary pressure values [P_so, 0], shape (2, 1).
        blast_params: Physical parameters for PDE residual computation.
    """

    collocation_points: np.ndarray  # Shape: (N, 1)
    bc_points: np.ndarray  # Shape: (2, 1)
    bc_values: np.ndarray  # Shape: (2, 1)
    blast_params: BlastParameters


@dataclass
class InverseTrainingData:
    """Data package for inverse PINN training.

    Attributes:
        sensor_observations: Sensor readings, shape (n_sensors * n_samples, 2) [time, pressure].
        standoff_distance: Known standoff distance R in meters.
        excluded_count: Number of physically invalid readings removed.
    """

    sensor_observations: np.ndarray  # Shape: (n_sensors * n_samples, 2)
    standoff_distance: float
    excluded_count: int


@dataclass
class PlateTrainingData:
    """Data package for plate PINN training.

    Attributes:
        collocation_points: Spatiotemporal collocation points, shape (N, 3) [x, y, t].
        bc_points: Boundary points, shape (M, 3).
        bc_values: Zero deflection on edges, shape (M, 1).
        ic_points: Initial condition points, shape (K, 3).
        ic_values: Zero initial deflection, shape (K, 1).
        pressure_field: Callable mapping spatial-temporal array to pressure values.
        plate_params: Material and geometry properties.
    """

    collocation_points: np.ndarray  # Shape: (N, 3)
    bc_points: np.ndarray  # Shape: (M, 3)
    bc_values: np.ndarray  # Shape: (M, 1)
    ic_points: np.ndarray  # Shape: (K, 3)
    ic_values: np.ndarray  # Shape: (K, 1)
    pressure_field: Callable[[np.ndarray], np.ndarray]
    plate_params: PlateParameters


# ---------------------------------------------------------------------------
# Model checkpoint
# ---------------------------------------------------------------------------


@dataclass
class ModelCheckpoint:
    """Serialized model state for persistence and dashboard loading.

    Attributes:
        model_state_dict: Neural network weights.
        optimizer_state_dict: Optimizer state for resuming training.
        training_config: Configuration used during training.
        loss_history: Per-component loss trajectories keyed by loss name.
        convergence_iteration: Iteration at which convergence was detected, or None.
        blast_params: Blast parameters (for forward model checkpoints).
        plate_params: Plate parameters (for plate model checkpoints).
        trainable_params: Learned parameters like P_so, b (for inverse model).
        metadata: Timestamps, versions, and other auxiliary information.
    """

    model_state_dict: Dict[str, torch.Tensor]
    optimizer_state_dict: Dict[str, Any]
    training_config: TrainingConfig
    loss_history: Dict[str, List[float]]
    convergence_iteration: Optional[int]
    blast_params: Optional[BlastParameters]
    plate_params: Optional[PlateParameters]
    trainable_params: Optional[Dict[str, float]]
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------------
# Inference results
# ---------------------------------------------------------------------------


@dataclass
class ForwardResult:
    """Output from forward PINN prediction.

    Attributes:
        t: Time array.
        P: Overpressure array P(t).
        P_so: Peak overpressure in Pa.
        t_plus: Positive phase duration in seconds.
        inference_time_ms: Wall-clock inference time in milliseconds.
    """

    t: np.ndarray
    P: np.ndarray
    P_so: float
    t_plus: float
    inference_time_ms: float


@dataclass
class InverseResult:
    """Output from inverse PINN recovery.

    Attributes:
        W_estimated: Recovered charge weight in kg.
        P_so_inferred: Inferred peak overpressure in Pa.
        b_inferred: Inferred decay parameter.
        final_loss: Final data-fitting loss value.
        excluded_readings: Count of invalid sensor readings filtered.
        convergence_iteration: Iteration at which convergence was reached.
    """

    W_estimated: float
    P_so_inferred: float
    b_inferred: float
    final_loss: float
    excluded_readings: int
    convergence_iteration: int


@dataclass
class PlateResult:
    """Output from plate PINN prediction.

    Attributes:
        w_field: Deflection field, shape (nx, ny, nt).
        max_deflection: Maximum deflection in meters.
        x_grid: Spatial x coordinates.
        y_grid: Spatial y coordinates.
        t_array: Time array.
        inference_time_ms: Wall-clock inference time in milliseconds.
    """

    w_field: np.ndarray
    max_deflection: float
    x_grid: np.ndarray
    y_grid: np.ndarray
    t_array: np.ndarray
    inference_time_ms: float
