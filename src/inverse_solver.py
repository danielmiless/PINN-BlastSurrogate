"""Inverse charge weight recovery module for PINN Blast Surrogate.

Provides the InverseBlastPINN class that recovers unknown charge weight W
from sparse noisy sensor data by treating P_so and b as trainable parameters
in a physics-informed neural network framework.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import deepxde as dde
import numpy as np
import torch

from src.data_gen import KingeryBulmashModel


class InverseBlastPINN:
    """DeepXDE-based inverse PINN for charge weight recovery.

    Recovers unknown blast parameters (P_so, b) from sparse noisy sensor
    observations by jointly optimizing neural network weights and trainable
    physical parameters. The recovered P_so is then inverted through the
    Kingery-Bulmash model to estimate charge weight W.

    Attributes:
        layer_sizes: Neural network layer dimensions.
        activation: Activation function name.
        device: Computation device ('cuda' or 'cpu').
        P_so_var: Trainable DeepXDE variable for peak overpressure.
        b_var: Trainable DeepXDE variable for decay parameter.
        kb_model: Kingery-Bulmash empirical model instance.
        model: The built DeepXDE model (set after build_model is called).
    """

    def __init__(
        self,
        layer_sizes: List[int] = [1, 64, 64, 64, 1],
        activation: str = "tanh",
        P_so_init: float = 1e5,
        b_init: float = 1.5,
        device: str = "cuda",
    ):
        """Initialize with trainable parameters P_so and b.

        Uses dde.Variable for learnable blast parameters that are optimized
        jointly with the network weights during training.

        Args:
            layer_sizes: List of integers specifying the network architecture.
                First element is input dimension, last is output dimension.
            activation: Activation function name (e.g., 'tanh', 'relu').
            P_so_init: Initial value for the trainable peak overpressure (Pa).
                Must be within [1e3, 1e8] Pa.
            b_init: Initial value for the trainable decay parameter.
                Must be within [0.1, 10.0].
            device: Computation device, 'cuda' or 'cpu'.
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.device = device

        # Clamp initial values to physically realistic bounds
        P_so_init = float(np.clip(P_so_init, 1e3, 1e8))
        b_init = float(np.clip(b_init, 0.1, 10.0))

        # Create trainable DeepXDE variables for P_so and b
        # dde.Variable returns a torch.Tensor with requires_grad=True
        self.P_so_var = dde.Variable(P_so_init)
        self.b_var = dde.Variable(b_init)

        # Kingery-Bulmash model for inversion
        self.kb_model = KingeryBulmashModel()

        # Model placeholder (set after build_model)
        self.model = None

    def validate_sensor_data(
        self, sensor_data: np.ndarray, R: float
    ) -> Tuple[np.ndarray, int]:
        """Filter physically invalid sensor readings.

        Removes readings that violate physical bounds:
        - Negative pressure during the positive phase (t >= 0 implies P >= 0
          in the positive phase of a Friedlander waveform)
        - Pressure exceeding the maximum Kingery-Bulmash overpressure for Z=0.5
          (the maximum physically plausible overpressure at very close range)

        If ALL readings are invalid, raises ValueError since no data remains
        for the inverse problem.

        Args:
            sensor_data: Array of sensor observations. Accepted shapes:
                - (n_sensors, n_samples, 2): 3D array with [time, pressure] pairs
                - (n_total, 2): 2D array already flattened with [time, pressure] pairs
            R: Standoff distance in meters.

        Returns:
            Tuple of (valid_data, n_excluded) where:
                valid_data: 2D array of shape (n_valid, 2) with [time, pressure]
                    containing only physically valid readings.
                n_excluded: Number of readings excluded as physically invalid.

        Raises:
            ValueError: If all readings are physically invalid.
        """
        # Reshape to 2D (n_total, 2) if needed
        if sensor_data.ndim == 3:
            n_sensors, n_samples, _ = sensor_data.shape
            flat_data = sensor_data.reshape(-1, 2)
        elif sensor_data.ndim == 2:
            flat_data = sensor_data.copy()
        else:
            raise ValueError(
                f"Sensor data must be 2D or 3D array, got shape {sensor_data.shape}"
            )

        n_total = flat_data.shape[0]

        # Compute KB maximum overpressure for Z = 0.5 (physical upper bound)
        P_max = self.kb_model.compute_P_so(0.5)

        # Build validity mask
        pressures = flat_data[:, 1]

        # Invalid condition 1: negative pressure during positive phase (t >= 0)
        # All sensor data is assumed to be in the positive phase [0, t_plus]
        negative_pressure = pressures < 0.0

        # Invalid condition 2: pressure exceeding KB maximum for Z = 0.5
        exceeds_max = pressures > P_max

        # Combined invalid mask
        invalid_mask = negative_pressure | exceeds_max

        # Valid readings
        valid_mask = ~invalid_mask
        n_excluded = int(np.sum(invalid_mask))

        # Check if all readings are invalid
        if n_excluded == n_total:
            raise ValueError(
                f"All {n_total} sensor readings were excluded as physically "
                f"invalid. Cannot proceed."
            )

        valid_data = flat_data[valid_mask]
        return valid_data, n_excluded

    def build_model(self, sensor_data: np.ndarray, R: float) -> dde.Model:
        """Construct the inverse DeepXDE model for parameter recovery.

        Builds a PINN model where P_so and b are trainable variables. The
        model minimizes a composite loss consisting of:
        - PDE residual: enforces Friedlander equation structure via the
          relationship between the network output and the trainable parameters
        - Data loss: fits the network output to sensor observations

        Args:
            sensor_data: Validated sensor observations of shape (n_points, 2)
                where columns are [time, pressure].
            R: Standoff distance in meters (known).

        Returns:
            The constructed dde.Model ready for training.
        """
        # Extract time range from sensor data
        t_min = float(sensor_data[:, 0].min())
        t_max = float(sensor_data[:, 0].max())

        # Use a slightly extended domain to avoid boundary issues
        t_domain_min = max(0.0, t_min - 0.01 * (t_max - t_min))
        t_domain_max = t_max + 0.01 * (t_max - t_min)

        # Store t_plus estimate for use in PDE residual
        self._t_plus_est = t_domain_max

        # Define temporal geometry
        geom = dde.geometry.TimeDomain(t_domain_min, t_domain_max)

        # Observation points from sensor data
        observe_t = sensor_data[:, 0:1]  # shape (n, 1)
        observe_P = sensor_data[:, 1:2]  # shape (n, 1)

        # Capture reference to self for closure
        P_so_var = self.P_so_var
        b_var = self.b_var
        t_plus_est = self._t_plus_est

        def pde_residual(t, P):
            """PDE residual enforcing Friedlander structure with trainable params.

            The Friedlander equation: P(t) = P_so * (1 - t/t_plus) * exp(-b*t/t_plus)
            We enforce the network output matches this form by penalizing:
            residual = P_net - P_so * (1 - t/t_plus) * exp(-b*t/t_plus)
            """
            tau = t / t_plus_est  # normalized time
            exp_term = torch.exp(-b_var * tau)

            # Expected P from Friedlander with trainable params
            P_expected = P_so_var * (1.0 - tau) * exp_term

            # Residual: network output should match Friedlander prediction
            residual = P - P_expected

            return residual

        # Create observation data component
        observe_points = dde.icbc.PointSetBC(observe_t, observe_P, component=0)

        # Build the data object
        data = dde.data.PDE(
            geom,
            pde_residual,
            [observe_points],
            num_domain=200,
            num_boundary=2,
            anchors=observe_t,
        )

        # Build the neural network
        net = dde.nn.FNN(
            self.layer_sizes,
            self.activation,
            "Glorot uniform",
        )

        # Create the model
        self.model = dde.Model(data, net)

        return self.model

    def recover_charge_weight(
        self,
        sensor_data: np.ndarray,
        R: float,
        max_iterations: int = 10000,
    ) -> Dict[str, float]:
        """Run inverse optimization to recover charge weight from sensor data.

        Validates sensor data, builds the inverse model, trains it, and then
        uses the inferred P_so with the Kingery-Bulmash model to recover W.

        Args:
            sensor_data: Array of sensor observations. Accepted shapes:
                - (n_sensors, n_samples, 2): 3D array with [time, pressure] pairs
                - (n_total, 2): 2D array already flattened with [time, pressure] pairs
            R: Known standoff distance in meters.
            max_iterations: Maximum number of training iterations. Default 10000.

        Returns:
            Dictionary containing:
                - 'W_estimated': Recovered charge weight in kg.
                - 'P_so_inferred': Inferred peak overpressure in Pa.
                - 'b_inferred': Inferred decay parameter (dimensionless).
                - 'final_loss': Final composite loss value.
                - 'excluded_readings': Count of physically invalid readings filtered.

        Raises:
            ValueError: If all sensor readings are physically invalid, or if
                the inferred P_so cannot be inverted to a valid charge weight.
        """
        # Step 1: Validate and filter sensor data
        valid_data, n_excluded = self.validate_sensor_data(sensor_data, R)

        # Step 2: Build the inverse model
        self.build_model(valid_data, R)

        # Step 3: Compile and train the model
        self.model.compile(
            "adam",
            lr=1e-3,
            external_trainable_variables=[self.P_so_var, self.b_var],
        )

        # Train the model
        loss_history, train_state = self.model.train(
            iterations=max_iterations,
            display_every=max_iterations,  # suppress verbose output
        )

        # Step 4: Extract inferred parameters
        P_so_inferred = float(self.P_so_var.item())
        b_inferred = float(self.b_var.item())

        # Clamp inferred values to physical bounds
        P_so_inferred = float(np.clip(P_so_inferred, 1e3, 1e8))
        b_inferred = float(np.clip(b_inferred, 0.1, 10.0))

        # Step 5: Get final loss
        # loss_history.loss_train is a list of arrays, each entry is per-loss-term
        final_loss = float(np.sum(loss_history.loss_train[-1]))

        # Step 6: Invert P_so to recover charge weight W
        W_estimated = self.kb_model.invert_P_so_to_W(P_so_inferred, R)

        return {
            "W_estimated": W_estimated,
            "P_so_inferred": P_so_inferred,
            "b_inferred": b_inferred,
            "final_loss": final_loss,
            "excluded_readings": n_excluded,
        }
