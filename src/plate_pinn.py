"""Kirchhoff Plate PINN module for structural plate response under blast loading.

Implements the PlatePINN class that solves the Kirchhoff thin-plate equation
D * ∇⁴w + ρh * w_tt = P(x, y, t) using DeepXDE with simply-supported boundary
conditions and zero initial conditions. Supports transfer learning from a
trained Forward Blast PINN.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional

import deepxde as dde
import numpy as np
import torch

from src.models import PlateParameters

if TYPE_CHECKING:
    pass  # ForwardBlastPINN will be imported here when blast_pinn.py exists


class PlatePINN:
    """DeepXDE-based PINN for plate deflection under blast loading.

    Solves the Kirchhoff thin-plate equation:
        D * ∇⁴w + ρh * ∂²w/∂t² = P(x, y, t)

    with simply-supported boundary conditions (w = 0, ∂²w/∂n² = 0 on edges)
    and zero initial conditions (w = 0, ∂w/∂t = 0 at t = 0).

    Attributes:
        layer_sizes: Neural network layer dimensions. Default [3, 128, 128, 128, 128, 1].
        activation: Activation function name. Default "tanh".
        forward_pinn: Optional trained ForwardBlastPINN for transfer learning.
        device: Computation device ("cuda" or "cpu").
        net: The DeepXDE neural network.
        model: The compiled DeepXDE model (set after build_model).
    """

    def __init__(
        self,
        layer_sizes: List[int] = [3, 128, 128, 128, 128, 1],
        activation: str = "tanh",
        forward_pinn=None,
        device: str = "cuda",
    ):
        """Initialize the PlatePINN.

        Args:
            layer_sizes: Network architecture. Input dim must be 3 (x, y, t),
                output dim must be 1 (w). Default: [3, 128, 128, 128, 128, 1].
            activation: Activation function name. Default: "tanh".
            forward_pinn: Optional trained ForwardBlastPINN instance for transfer
                learning. If provided, hidden-layer weights from the forward PINN
                are used to initialize the first compatible layers of this network.
            device: Computation device. Default: "cuda".
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.forward_pinn = forward_pinn
        self.device = device
        self.model: Optional[dde.Model] = None
        self.net: Optional[dde.nn.FNN] = None
        self._plate_params: Optional[PlateParameters] = None

        # Set DeepXDE backend to PyTorch
        dde.config.set_default_float("float32")

        # Build the neural network
        self.net = dde.nn.FNN(
            layer_sizes,
            activation,
            "Glorot uniform",
        )

        # Apply transfer learning if forward_pinn is provided
        if forward_pinn is not None:
            self._apply_transfer_learning(forward_pinn)

    def _apply_transfer_learning(self, forward_pinn) -> None:
        """Transfer weights from a trained ForwardBlastPINN to this network.

        Copies hidden-layer weights from the forward PINN to initialize
        compatible layers. Only layers with matching dimensions are transferred.

        Args:
            forward_pinn: A trained ForwardBlastPINN instance with accessible
                network parameters.
        """
        try:
            # Get state dicts from both networks
            if hasattr(forward_pinn, 'net') and forward_pinn.net is not None:
                source_state = forward_pinn.net.state_dict()
                target_state = self.net.state_dict()

                # Transfer weights for layers with matching dimensions
                for (src_name, src_param), (tgt_name, tgt_param) in zip(
                    source_state.items(), target_state.items()
                ):
                    if src_param.shape == tgt_param.shape:
                        target_state[tgt_name] = src_param.clone()
                    else:
                        # Skip layers with incompatible dimensions
                        break

                self.net.load_state_dict(target_state)
        except (AttributeError, RuntimeError):
            # If transfer learning fails, continue with random initialization
            pass

    def validate_inputs(
        self,
        plate_params: PlateParameters,
        pressure_field: np.ndarray,
        P_so: Optional[float] = None,
    ) -> None:
        """Validate plate parameters and pressure field physical bounds.

        Checks that all plate parameters are within supported ranges and that
        the pressure field does not contain physically invalid values.

        Args:
            plate_params: PlateParameters dataclass with geometry and material
                properties.
            pressure_field: Numpy array of pressure values to validate.
            P_so: Optional reference peak overpressure. If provided, values
                exceeding 10 * P_so are considered unphysical. If not provided,
                the 99th percentile of the field is used as estimate.

        Raises:
            ValueError: If any plate parameter is outside its supported range,
                or if the pressure field violates physical constraints.
        """
        # Validate plate parameters
        ranges = {
            "a": (plate_params.a, 0.3, 3.0),
            "b_dim": (plate_params.b_dim, 0.3, 3.0),
            "h": (plate_params.h, 0.002, 0.05),
            "E": (plate_params.E, 60e9, 220e9),
            "rho": (plate_params.rho, 2500.0, 8500.0),
            "nu": (plate_params.nu, 0.25, 0.35),
        }

        for name, (value, min_val, max_val) in ranges.items():
            if value < min_val or value > max_val:
                raise ValueError(
                    f"Plate parameter {name} = {value} outside supported range "
                    f"[{min_val}, {max_val}]"
                )

        # Validate pressure field
        if pressure_field is not None and pressure_field.size > 0:
            # Check for negative values during positive phase
            if np.any(pressure_field < 0):
                raise ValueError(
                    "Pressure field violates constraint: negative pressure values "
                    "detected during positive phase"
                )

            # Check for values exceeding 10 * P_so
            if P_so is not None:
                P_so_ref = P_so
            else:
                # Estimate P_so from the field (99th percentile)
                sorted_vals = np.sort(pressure_field.ravel())
                n = len(sorted_vals)
                P_so_ref = sorted_vals[max(0, int(0.99 * n) - 1)]

            if P_so_ref > 0:
                max_allowed = 10.0 * P_so_ref
                if np.any(pressure_field > max_allowed):
                    raise ValueError(
                        "Pressure field violates constraint: values exceed "
                        "10 * P_so (maximum physically plausible overpressure)"
                    )

    def build_model(
        self,
        plate_params: PlateParameters,
        pressure_field: Callable[[np.ndarray], np.ndarray],
    ) -> dde.Model:
        """Construct the DeepXDE model for Kirchhoff plate deflection.

        Sets up the spatiotemporal geometry, PDE residual (Kirchhoff equation),
        simply-supported boundary conditions, and zero initial conditions.

        The Kirchhoff plate PDE:
            D * ∇⁴w + ρh * ∂²w/∂t² = P(x, y, t)

        where D = E * h³ / (12 * (1 - ν²)) is the flexural rigidity.

        Boundary conditions (simply-supported):
            w = 0 on all four edges
            ∂²w/∂n² = 0 on all four edges

        Initial conditions:
            w(x, y, 0) = 0
            ∂w/∂t(x, y, 0) = 0

        Args:
            plate_params: PlateParameters with geometry and material properties.
            pressure_field: Callable mapping (N, 3) array of [x, y, t] points
                to (N, 1) array of pressure values P(x, y, t).

        Returns:
            A compiled dde.Model ready for training.
        """
        self._plate_params = plate_params

        # Compute flexural rigidity
        D = (
            plate_params.E
            * plate_params.h ** 3
            / (12.0 * (1.0 - plate_params.nu ** 2))
        )
        rho_h = plate_params.rho * plate_params.h

        # Define geometry: Rectangle [0, a] x [0, b_dim]
        geom = dde.geometry.Rectangle([0, 0], [plate_params.a, plate_params.b_dim])

        # Define time domain: [0, 2 * t_plus]
        # We need t_plus from the pressure field context. Since build_model
        # doesn't receive t_plus directly, we'll infer it from plate_params context
        # or set a reasonable default. The design says [0, 2*t_plus].
        # For now, store pressure_field and use a time domain that can be set.
        # We'll use a default t_plus that can be overridden.
        # The caller should provide this through the pressure_field's temporal extent.
        # We'll set t_end as an attribute that can be configured.
        if not hasattr(self, '_t_end') or self._t_end is None:
            # Default to a reasonable blast duration if not set
            self._t_end = 0.02  # 20ms default, can be overridden

        timedomain = dde.geometry.TimeDomain(0, self._t_end)

        # Combine spatial and temporal geometry
        geomtime = dde.geometry.GeometryXTime(geom, timedomain)

        # Define the Kirchhoff PDE residual
        def kirchhoff_pde(x, w):
            """Compute PDE residual: D * ∇⁴w + ρh * w_tt - P(x,y,t) = 0.

            Uses torch.autograd.grad for 3rd and 4th order spatial derivatives
            since dde.grad.hessian only handles 2nd order from network outputs.

            Args:
                x: Input tensor of shape (N, 3) with columns [x, y, t].
                w: Network output tensor of shape (N, 1), the deflection.

            Returns:
                PDE residual tensor of shape (N, 1).
            """
            # Second derivatives via DeepXDE hessian (from network output)
            d2w_xx = dde.grad.hessian(w, x, component=0, i=0, j=0)
            d2w_yy = dde.grad.hessian(w, x, component=0, i=1, j=1)
            d2w_tt = dde.grad.hessian(w, x, component=0, i=2, j=2)

            # Third derivatives via torch.autograd.grad
            # ∂³w/∂x³ = ∂/∂x(∂²w/∂x²)
            d3w_xxx = torch.autograd.grad(
                d2w_xx, x,
                grad_outputs=torch.ones_like(d2w_xx),
                create_graph=True, retain_graph=True,
            )[0][:, 0:1]

            # ∂³w/∂x²∂y = ∂/∂y(∂²w/∂x²)
            d3w_xxy = torch.autograd.grad(
                d2w_xx, x,
                grad_outputs=torch.ones_like(d2w_xx),
                create_graph=True, retain_graph=True,
            )[0][:, 1:2]

            # ∂³w/∂y³ = ∂/∂y(∂²w/∂y²)
            d3w_yyy = torch.autograd.grad(
                d2w_yy, x,
                grad_outputs=torch.ones_like(d2w_yy),
                create_graph=True, retain_graph=True,
            )[0][:, 1:2]

            # Fourth derivatives via torch.autograd.grad
            # ∂⁴w/∂x⁴ = ∂/∂x(∂³w/∂x³)
            d4w_xxxx = torch.autograd.grad(
                d3w_xxx, x,
                grad_outputs=torch.ones_like(d3w_xxx),
                create_graph=True, retain_graph=True,
            )[0][:, 0:1]

            # ∂⁴w/∂x²∂y² = ∂/∂y(∂³w/∂x²∂y)
            d4w_xxyy = torch.autograd.grad(
                d3w_xxy, x,
                grad_outputs=torch.ones_like(d3w_xxy),
                create_graph=True, retain_graph=True,
            )[0][:, 1:2]

            # ∂⁴w/∂y⁴ = ∂/∂y(∂³w/∂y³)
            d4w_yyyy = torch.autograd.grad(
                d3w_yyy, x,
                grad_outputs=torch.ones_like(d3w_yyy),
                create_graph=True, retain_graph=True,
            )[0][:, 1:2]

            # Biharmonic operator: ∇⁴w = ∂⁴w/∂x⁴ + 2∂⁴w/∂x²∂y² + ∂⁴w/∂y⁴
            nabla4_w = d4w_xxxx + 2.0 * d4w_xxyy + d4w_yyyy

            # Pressure loading term
            P = pressure_field(x)
            if not isinstance(P, torch.Tensor):
                P = torch.tensor(P, dtype=torch.float32, device=x.device)
            if P.ndim == 1:
                P = P.unsqueeze(1)

            # PDE: D * ∇⁴w + ρh * w_tt = P
            # Residual: D * ∇⁴w + ρh * w_tt - P = 0
            residual = D * nabla4_w + rho_h * d2w_tt - P

            return residual

        # Boundary conditions: w = 0 on all edges (simply-supported)
        def boundary_left(x, on_boundary):
            """Left edge: x = 0."""
            return on_boundary and np.isclose(x[0], 0)

        def boundary_right(x, on_boundary):
            """Right edge: x = a."""
            return on_boundary and np.isclose(x[0], plate_params.a)

        def boundary_bottom(x, on_boundary):
            """Bottom edge: y = 0."""
            return on_boundary and np.isclose(x[1], 0)

        def boundary_top(x, on_boundary):
            """Top edge: y = b_dim."""
            return on_boundary and np.isclose(x[1], plate_params.b_dim)

        # w = 0 on all edges
        bc_left = dde.icbc.DirichletBC(
            geomtime, lambda x: 0, boundary_left
        )
        bc_right = dde.icbc.DirichletBC(
            geomtime, lambda x: 0, boundary_right
        )
        bc_bottom = dde.icbc.DirichletBC(
            geomtime, lambda x: 0, boundary_bottom
        )
        bc_top = dde.icbc.DirichletBC(
            geomtime, lambda x: 0, boundary_top
        )

        # ∂²w/∂n² = 0 on edges (simply-supported moment condition)
        # For left/right edges (normal in x-direction): ∂²w/∂x² = 0
        # For top/bottom edges (normal in y-direction): ∂²w/∂y² = 0
        bc_moment_left = dde.icbc.OperatorBC(
            geomtime,
            lambda x, w, _: dde.grad.hessian(w, x, i=0, j=0),
            boundary_left,
        )
        bc_moment_right = dde.icbc.OperatorBC(
            geomtime,
            lambda x, w, _: dde.grad.hessian(w, x, i=0, j=0),
            boundary_right,
        )
        bc_moment_bottom = dde.icbc.OperatorBC(
            geomtime,
            lambda x, w, _: dde.grad.hessian(w, x, i=1, j=1),
            boundary_bottom,
        )
        bc_moment_top = dde.icbc.OperatorBC(
            geomtime,
            lambda x, w, _: dde.grad.hessian(w, x, i=1, j=1),
            boundary_top,
        )

        # Initial conditions: w(x, y, 0) = 0 and ∂w/∂t(x, y, 0) = 0
        ic_w = dde.icbc.IC(
            geomtime, lambda x: 0, lambda _, on_initial: on_initial
        )

        # Velocity IC: ∂w/∂t(x, y, 0) = 0
        # Use PointSetOperatorBC with points at t=0 since OperatorBC
        # can produce NaN when combined with GeometryXTime initial conditions.
        n_ic_vel_points = 200
        x_ic = np.random.uniform(0, plate_params.a, (n_ic_vel_points, 1))
        y_ic = np.random.uniform(0, plate_params.b_dim, (n_ic_vel_points, 1))
        t_ic = np.zeros((n_ic_vel_points, 1))
        ic_vel_points = np.hstack([x_ic, y_ic, t_ic])
        ic_vel_values = np.zeros((n_ic_vel_points, 1))

        ic_dwdt = dde.icbc.PointSetOperatorBC(
            ic_vel_points,
            ic_vel_values,
            lambda x, w, X: dde.grad.jacobian(w, x, i=0, j=2),
        )

        # Assemble all boundary and initial conditions
        bcs_ics = [
            bc_left, bc_right, bc_bottom, bc_top,
            bc_moment_left, bc_moment_right, bc_moment_bottom, bc_moment_top,
            ic_w, ic_dwdt,
        ]

        # Create the PDE data
        data = dde.data.TimePDE(
            geomtime,
            kirchhoff_pde,
            bcs_ics,
            num_domain=2000,
            num_boundary=500,
            num_initial=500,
        )

        # Build the model
        self.model = dde.Model(data, self.net)

        # Compile with Adam optimizer
        self.model.compile(
            "adam",
            lr=1e-3,
        )

        return self.model

    def set_time_end(self, t_end: float) -> None:
        """Set the temporal domain endpoint.

        Should be called before build_model to configure the time domain
        as [0, t_end], typically t_end = 2 * t_plus.

        Args:
            t_end: End time in seconds for the temporal domain.
        """
        self._t_end = t_end

    def predict(
        self, x: np.ndarray, y: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Predict the deflection field w(x, y, t).

        Evaluates the trained network at a meshgrid of (x, y, t) coordinates
        and returns the deflection field reshaped to (nx, ny, nt).

        Args:
            x: 1-D array of x coordinates, shape (nx,).
            y: 1-D array of y coordinates, shape (ny,).
            t: 1-D array of time values, shape (nt,).

        Returns:
            Deflection field w of shape (nx, ny, nt) in meters.

        Raises:
            RuntimeError: If model has not been built and trained yet.
        """
        if self.model is None:
            raise RuntimeError(
                "Model has not been built yet. Call build_model() first."
            )

        nx = len(x)
        ny = len(y)
        nt = len(t)

        # Create meshgrid of all (x, y, t) combinations
        xx, yy, tt = np.meshgrid(x, y, t, indexing='ij')
        points = np.column_stack([
            xx.ravel(),
            yy.ravel(),
            tt.ravel(),
        ])

        # Run inference
        w_flat = self.model.predict(points)

        # Reshape to (nx, ny, nt)
        w_field = w_flat.reshape(nx, ny, nt)

        return w_field
