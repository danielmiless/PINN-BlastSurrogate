"""Forward Blast PINN module for overpressure prediction.

Implements a DeepXDE-based physics-informed neural network that solves the
Friedlander blast wave equation as a forward problem given known charge
weight W, standoff distance R, and decay parameter b.
"""

from __future__ import annotations

from typing import List, Optional

import deepxde as dde
import numpy as np
import torch

from src.data_gen import KingeryBulmashModel
from src.models import BlastParameters


class ForwardBlastPINN:
    """DeepXDE-based PINN for forward overpressure prediction.

    Solves the Friedlander equation P(t) = P_so * (1 - t/t_plus) * exp(-b*t/t_plus)
    as a physics-informed neural network with:
    - PDE residual: the Friedlander ODE enforced at collocation points
    - Dirichlet BC: P(0) = P_so
    - Terminal condition: P(t_plus) = 0

    Attributes:
        layer_sizes: Network architecture as list of layer widths.
        activation: Activation function name (e.g., "tanh").
        device: Computation device ("cuda" or "cpu").
        model: The built DeepXDE model (None until build_model is called).
        blast_params: The BlastParameters for the current model (None until build_model is called).
    """

    # Valid input ranges
    _W_RANGE = (1.0, 1000.0)
    _R_RANGE = (1.0, 100.0)
    _b_RANGE = (0.1, 10.0)

    def __init__(
        self,
        layer_sizes: List[int] = None,
        activation: str = "tanh",
        device: str = "cuda",
    ):
        """Initialize network architecture and configuration.

        Args:
            layer_sizes: List of integers defining the network width at each layer.
                Input dimension should be 1 (time), output dimension should be 1 (pressure).
                Default: [1, 64, 64, 64, 1].
            activation: Activation function name supported by DeepXDE. Default: "tanh".
            device: Computation device, "cuda" or "cpu". Falls back to CPU if CUDA
                is unavailable. Default: "cuda".
        """
        if layer_sizes is None:
            layer_sizes = [1, 64, 64, 64, 1]

        self.layer_sizes = layer_sizes
        self.activation = activation

        # Determine device with graceful fallback
        if device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = device

        self.model: Optional[dde.Model] = None
        self.blast_params: Optional[BlastParameters] = None
        self._kb_model = KingeryBulmashModel()
        self._net: Optional[dde.nn.FNN] = None

    def validate_inputs(self, W: float, R: float, b: float) -> None:
        """Validate that input parameters are within physically valid ranges.

        Args:
            W: Charge weight in kg TNT equivalent.
            R: Standoff distance in meters.
            b: Waveform decay parameter (dimensionless).

        Raises:
            ValueError: If any parameter is outside its valid range.
                Message format: "Parameter {name} = {value} is out of valid range [{min}, {max}]"
        """
        self._check_range("W", W, *self._W_RANGE)
        self._check_range("R", R, *self._R_RANGE)
        self._check_range("b", b, *self._b_RANGE)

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

    def build_model(self, W: float, R: float, b: float) -> dde.Model:
        """Construct DeepXDE model for the forward Friedlander problem.

        Sets up the PINN with:
        - TimeDomain geometry [0, t_plus]
        - PDE residual enforcing the Friedlander ODE
        - Dirichlet BC: P(0) = P_so
        - Terminal condition: P(t_plus) = 0
        - At least 1000 collocation points sampled uniformly

        Args:
            W: Charge weight in kg TNT equivalent, must be in [1, 1000].
            R: Standoff distance in meters, must be in [1, 100].
            b: Waveform decay parameter, must be in [0.1, 10.0].

        Returns:
            The constructed DeepXDE Model ready for training.

        Raises:
            ValueError: If parameters are outside valid ranges.
        """
        self.validate_inputs(W, R, b)

        # Compute blast parameters from Kingery-Bulmash model
        Z = R / (W ** (1.0 / 3.0))
        kb_params = self._kb_model.compute_blast_params(Z)

        # Store blast parameters with the user-provided b value
        self.blast_params = BlastParameters(
            W=W,
            R=R,
            Z=Z,
            P_so=kb_params.P_so,
            t_plus=kb_params.t_plus,
            b=b,
            impulse=kb_params.impulse,
        )

        P_so = self.blast_params.P_so
        t_plus = self.blast_params.t_plus

        # Define temporal domain [0, t_plus]
        geom = dde.geometry.TimeDomain(0.0, t_plus)

        # Define the Friedlander ODE residual
        # Analytical: P(t) = P_so * (1 - t/t_plus) * exp(-b * t/t_plus)
        # Differentiate to get the ODE:
        # dP/dt = P_so * exp(-b*t/t_plus) * [-1/t_plus - (b/t_plus)*(1 - t/t_plus)]
        #       = P_so * exp(-b*t/t_plus) * [(-1 - b + b*t/t_plus) / t_plus]
        #
        # Rearranging as a PDE residual:
        # dP/dt + (b/t_plus)*P + (P_so/t_plus)*exp(-b*t/t_plus) = 0
        #
        # This is the Friedlander ODE in first-order form.
        def pde_residual(t, P):
            """Compute the PDE residual for the Friedlander equation.

            The Friedlander ODE:
                dP/dt + (b/t_plus)*P(t) + (P_so/t_plus)*exp(-b*t/t_plus) = 0

            Args:
                t: Input time tensor, shape (N, 1).
                P: Network output (predicted pressure), shape (N, 1).

            Returns:
                Residual tensor, shape (N, 1). Should be zero for exact solution.
            """
            dP_dt = dde.grad.jacobian(P, t)
            tau = t / t_plus
            residual = dP_dt + (b / t_plus) * P + (P_so / t_plus) * torch.exp(-b * tau)
            return residual

        # Boundary condition at t=0: P(0) = P_so (Dirichlet)
        def bc_func(t, on_boundary):
            """Select the left boundary (t=0)."""
            return np.isclose(t[0], 0.0)

        bc = dde.icbc.DirichletBC(
            geom, lambda t: P_so, bc_func
        )

        # Terminal condition at t=t_plus: P(t_plus) = 0
        def terminal_func(t, on_boundary):
            """Select the right boundary (t=t_plus)."""
            return np.isclose(t[0], t_plus)

        terminal_bc = dde.icbc.DirichletBC(
            geom, lambda t: 0.0, terminal_func
        )

        # Create PDE problem with at least 1000 collocation points
        data = dde.data.PDE(
            geom,
            pde_residual,
            [bc, terminal_bc],
            num_domain=1000,
            num_boundary=2,
        )

        # Build the neural network
        self._net = dde.nn.FNN(
            self.layer_sizes,
            self.activation,
            "Glorot uniform",
        )

        # Build and store the model
        self.model = dde.Model(data, self._net)

        # Compile the model so it can be used for prediction immediately
        # (training will re-compile with appropriate optimizer settings)
        self.model.compile("adam", lr=1e-3)

        return self.model

    def predict(self, t: np.ndarray) -> np.ndarray:
        """Run inference on the trained model for given time points.

        Args:
            t: Array of time points at which to predict overpressure.
                Can be 1-D (shape (N,)) or 2-D (shape (N, 1)).

        Returns:
            Array of predicted overpressure values P(t), shape (N,).

        Raises:
            RuntimeError: If model has not been built/trained yet.
        """
        if self.model is None:
            raise RuntimeError(
                "Model has not been built yet. Call build_model() first."
            )

        # Ensure t is 2-D for DeepXDE
        if t.ndim == 1:
            t = t.reshape(-1, 1)

        prediction = self.model.predict(t)

        # Flatten output
        return prediction.flatten()

    def predict_field(
        self, x: np.ndarray, y: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Predict 2D pressure field P(x, y, t) assuming spherical decay.

        Computes P(x, y, t) = P(t) * (R / distance)^n where:
        - distance = sqrt(x^2 + y^2)
        - n = 1 (spherical decay exponent for pressure)
        - R is the standoff distance used in build_model

        The temporal pressure P(t) is obtained from the trained PINN, and the
        spatial decay follows a 1/r law scaled so that P(R, 0, t) = P(t).

        Args:
            x: Array of x-coordinates, shape (nx,).
            y: Array of y-coordinates, shape (ny,).
            t: Array of time points, shape (nt,).

        Returns:
            3D array of pressure values, shape (nx, ny, nt).

        Raises:
            RuntimeError: If model has not been built/trained yet.
        """
        if self.model is None or self.blast_params is None:
            raise RuntimeError(
                "Model has not been built yet. Call build_model() first."
            )

        R = self.blast_params.R

        # Get temporal pressure from the PINN
        P_t = self.predict(t)  # shape (nt,)

        # Compute spatial distance field
        # distance[i, j] = sqrt(x[i]^2 + y[j]^2)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        distance = np.sqrt(xx**2 + yy**2)

        # Avoid division by zero at the origin
        distance = np.maximum(distance, 1e-10)

        # Spherical decay: P(x,y,t) = P(t) * (R / distance)
        # n=1 for pressure spherical decay
        decay = R / distance  # shape (nx, ny)

        # Construct 3D field: (nx, ny, nt)
        P_field = decay[:, :, np.newaxis] * P_t[np.newaxis, np.newaxis, :]

        return P_field

    def get_hidden_features(self, inputs: np.ndarray) -> np.ndarray:
        """Extract hidden-layer activations for transfer learning.

        Returns the output of the last hidden layer (before the output layer)
        for the given input points. These features can be used as additional
        inputs to the Plate PINN for transfer learning.

        Args:
            inputs: Input array of time points, shape (N,) or (N, 1).

        Returns:
            Array of hidden features, shape (N, hidden_size) where hidden_size
            is the width of the last hidden layer.

        Raises:
            RuntimeError: If model has not been built yet.
        """
        if self._net is None:
            raise RuntimeError(
                "Model has not been built yet. Call build_model() first."
            )

        # Ensure inputs are 2-D
        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)

        # Convert to tensor
        t_tensor = torch.tensor(inputs, dtype=torch.float32)

        if self.device == "cuda" and torch.cuda.is_available():
            t_tensor = t_tensor.to("cuda")

        # Forward pass through the network layers except the last one
        # DeepXDE FNN stores layers in self._net.linears (ModuleList of Linear layers)
        # and the activation function in self._net.activation (a callable)
        self._net.eval()

        with torch.no_grad():
            x = t_tensor
            # Process through all layers except the output layer
            linears = self._net.linears
            activation = self._net.activation
            for i, linear in enumerate(linears[:-1]):
                x = linear(x)
                x = activation(x)

        return x.cpu().numpy()
