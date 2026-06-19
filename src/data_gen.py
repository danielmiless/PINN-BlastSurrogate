"""Synthetic data generation module for PINN Blast Surrogate.

Provides the Kingery-Bulmash empirical model for computing blast parameters
from scaled distance, Friedlander waveform generation, sensor data synthesis,
and Navier series reference plate deflection solutions.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats.qmc import LatinHypercube

from src.models import BlastParameters, PlateParameters


class KingeryBulmashModel:
    """Empirical polynomial fits from UFC 3-340-02 for hemispherical surface burst.

    Computes peak overpressure P_so, positive phase duration t_plus, and
    positive phase impulse as functions of scaled distance Z using log-polynomial
    fits. The polynomial coefficients produce monotonically decreasing P_so
    with increasing Z over the valid range [0.05, 40] m/kg^(1/3).
    """

    # Valid range for scaled distance Z (m/kg^(1/3))
    Z_MIN = 0.05
    Z_MAX = 40.0

    # Polynomial coefficients for log10(P_so) in kPa as a function of log10(Z)
    # where Z is in m/kg^(1/3). These are simplified fits based on UFC 3-340-02
    # hemispherical surface burst data ensuring strict monotonic decrease.
    # log10(P_so_kPa) = sum(c_i * (log10(Z))^i) for i = 0..5
    _PSO_COEFFS = np.array([
        2.7807,    # c0 - constant term
        -1.6958,   # c1 - linear
        -0.1536,   # c2 - quadratic
        0.0432,    # c3 - cubic
        -0.0102,   # c4 - quartic
        0.0,       # c5 - quintic (zero for stability)
    ])

    # Polynomial coefficients for log10(t_plus / W^(1/3)) in ms/kg^(1/3)
    # as a function of log10(Z)
    _TPLUS_COEFFS = np.array([
        -0.2024,   # c0
        0.9807,    # c1
        -0.1442,   # c2
        -0.0245,   # c3
        0.0124,    # c4
        0.0,       # c5
    ])

    # Polynomial coefficients for log10(impulse / W^(1/3)) in kPa·ms/kg^(1/3)
    # as a function of log10(Z)
    _IMPULSE_COEFFS = np.array([
        2.5208,    # c0
        -1.1942,   # c1
        -0.1384,   # c2
        0.0355,    # c3
        -0.0079,   # c4
        0.0,       # c5
    ])

    def _validate_Z(self, Z: float) -> None:
        """Validate that scaled distance Z is within the polynomial fit range.

        Args:
            Z: Scaled distance in m/kg^(1/3).

        Raises:
            ValueError: If Z is outside the valid range [0.05, 40].
        """
        if Z < self.Z_MIN or Z > self.Z_MAX:
            raise ValueError(
                f"Scaled distance Z = {Z:.4f} outside valid range "
                f"[{self.Z_MIN}, {self.Z_MAX}] m/kg^(1/3)"
            )

    def _eval_log_polynomial(self, coeffs: np.ndarray, log10_Z: float) -> float:
        """Evaluate a polynomial in log10(Z).

        Args:
            coeffs: Polynomial coefficients [c0, c1, c2, ...].
            log10_Z: log10 of the scaled distance.

        Returns:
            The polynomial value (in log10 space of the output quantity).
        """
        result = 0.0
        for i, c in enumerate(coeffs):
            result += c * (log10_Z ** i)
        return result

    def _compute_P_so_kPa(self, Z: float) -> float:
        """Compute peak overpressure in kPa from scaled distance Z.

        Args:
            Z: Scaled distance in m/kg^(1/3), must be in [0.05, 40].

        Returns:
            Peak overpressure P_so in kPa.
        """
        log10_Z = np.log10(Z)
        log10_P_so = self._eval_log_polynomial(self._PSO_COEFFS, log10_Z)
        return 10.0 ** log10_P_so

    def _compute_t_plus_scaled(self, Z: float) -> float:
        """Compute scaled positive phase duration t_plus/W^(1/3) in ms/kg^(1/3).

        Args:
            Z: Scaled distance in m/kg^(1/3), must be in [0.05, 40].

        Returns:
            Scaled positive phase duration in ms/kg^(1/3).
        """
        log10_Z = np.log10(Z)
        log10_t = self._eval_log_polynomial(self._TPLUS_COEFFS, log10_Z)
        return 10.0 ** log10_t

    def _compute_impulse_scaled(self, Z: float) -> float:
        """Compute scaled impulse i/W^(1/3) in kPa·ms/kg^(1/3).

        Args:
            Z: Scaled distance in m/kg^(1/3), must be in [0.05, 40].

        Returns:
            Scaled impulse in kPa·ms/kg^(1/3).
        """
        log10_Z = np.log10(Z)
        log10_i = self._eval_log_polynomial(self._IMPULSE_COEFFS, log10_Z)
        return 10.0 ** log10_i

    def _compute_b_from_impulse(
        self, P_so_Pa: float, t_plus_s: float, impulse_Pa_s: float
    ) -> float:
        """Compute the Friedlander decay parameter b from the impulse relation.

        The Friedlander impulse integral is:
            I = P_so * t_plus * (1/b - 1/b^2 * (1 - exp(-b)))

        We solve for b numerically given P_so, t_plus, and the target impulse.

        The normalized impulse I/(P_so*t_plus) is a monotonically decreasing
        function of b, ranging from 0.5 (b→0) to 0 (b→∞). If the normalized
        impulse exceeds 0.5, this indicates the polynomial fits are inconsistent
        at that Z value, and we clamp to produce a physically reasonable b.

        Args:
            P_so_Pa: Peak overpressure in Pa.
            t_plus_s: Positive phase duration in seconds.
            impulse_Pa_s: Positive phase impulse in Pa·s.

        Returns:
            Decay parameter b (dimensionless), clamped to [0.1, 10.0].
        """
        if P_so_Pa <= 0 or t_plus_s <= 0:
            return 1.0  # fallback

        I_normalized = impulse_Pa_s / (P_so_Pa * t_plus_s)

        # The analytical normalized impulse function of b:
        # g(b) = 1/b - (1 - exp(-b)) / b^2
        # g(b) is monotonically decreasing from 0.5 (b→0+) to 0 (b→∞)
        # So I_normalized must be in (0, 0.5) for a valid solution.
        # Clamp to valid range for root finding
        I_normalized = np.clip(I_normalized, 1e-6, 0.4999)

        def f(b_val: float) -> float:
            """Residual: g(b) - I_normalized."""
            return (1.0 / b_val - (1.0 - np.exp(-b_val)) / (b_val ** 2)) - I_normalized

        try:
            b = brentq(f, 0.01, 100.0, xtol=1e-8)
        except ValueError:
            # If root not found, use a reasonable default
            b = 1.5

        # Clamp to physically meaningful range
        return float(np.clip(b, 0.1, 10.0))

    def compute_blast_params(self, Z: float) -> BlastParameters:
        """Compute blast parameters from scaled distance Z using KB polynomial fits.

        Uses UFC 3-340-02 hemispherical surface burst polynomial fits to compute
        peak overpressure, positive phase duration, and impulse. The decay
        parameter b is derived from the impulse relation.

        For a given Z, this assumes W=1 kg so that R = Z * W^(1/3) = Z.

        Args:
            Z: Scaled distance in m/kg^(1/3), must be in [0.05, 40].

        Returns:
            BlastParameters dataclass with computed values.
            W is set to 1.0 kg, R = Z (since Z = R/W^(1/3) and W=1).

        Raises:
            ValueError: If Z is outside the valid range [0.05, 40].
        """
        self._validate_Z(Z)

        # Compute scaled quantities
        P_so_kPa = self._compute_P_so_kPa(Z)
        t_plus_scaled_ms = self._compute_t_plus_scaled(Z)  # ms/kg^(1/3)
        impulse_scaled_kPa_ms = self._compute_impulse_scaled(Z)  # kPa·ms/kg^(1/3)

        # Convert to SI units (assuming W = 1 kg for reference)
        W = 1.0  # kg
        W_third = W ** (1.0 / 3.0)  # = 1.0
        R = Z * W_third  # = Z when W = 1

        P_so_Pa = P_so_kPa * 1000.0  # kPa → Pa
        t_plus_s = t_plus_scaled_ms * W_third / 1000.0  # ms/kg^(1/3) * kg^(1/3) → s
        impulse_Pa_s = impulse_scaled_kPa_ms * W_third * 1000.0 / 1000.0  # kPa·ms/kg^(1/3) * kg^(1/3) → Pa·s
        # kPa·ms → Pa·s: multiply by 1000 (kPa→Pa) and divide by 1000 (ms→s) = ×1

        # Compute decay parameter b from impulse relation
        b = self._compute_b_from_impulse(P_so_Pa, t_plus_s, impulse_Pa_s)

        return BlastParameters(
            W=W,
            R=R,
            Z=Z,
            P_so=P_so_Pa,
            t_plus=t_plus_s,
            b=b,
            impulse=impulse_Pa_s,
        )

    def compute_P_so(self, Z: float) -> float:
        """Compute only peak overpressure P_so in Pa from scaled distance Z.

        Convenience method for use in inversion. Validates Z range.

        Args:
            Z: Scaled distance in m/kg^(1/3), must be in [0.05, 40].

        Returns:
            Peak overpressure in Pa.

        Raises:
            ValueError: If Z is outside the valid range [0.05, 40].
        """
        self._validate_Z(Z)
        return self._compute_P_so_kPa(Z) * 1000.0

    def invert_P_so_to_W(self, P_so: float, R: float, tol: float = 1e-4) -> float:
        """Numerical inversion: given P_so and R, recover W via root-finding.

        Finds the charge weight W such that KB_model(R / W^(1/3)) = P_so.
        Uses Brent's method (scipy.optimize.brentq) for robust convergence.

        Args:
            P_so: Target peak overpressure in Pa.
            R: Standoff distance in meters.
            tol: Relative tolerance for the root-finding. Default 1e-4.

        Returns:
            Recovered charge weight W in kg.

        Raises:
            ValueError: If no valid W exists within physically meaningful bounds,
                or if the resulting Z would be outside [0.05, 40].
        """
        # Determine W bounds from Z range constraints:
        # Z = R / W^(1/3) → W = (R / Z)^3
        # Z_min = 0.05 → W_max = (R / 0.05)^3
        # Z_max = 40.0 → W_min = (R / 40.0)^3
        W_min = (R / self.Z_MAX) ** 3
        W_max = (R / self.Z_MIN) ** 3

        # Clamp to physically reasonable range
        W_min = max(W_min, 1e-6)

        def objective(W: float) -> float:
            """Residual function: computed P_so - target P_so."""
            Z = R / (W ** (1.0 / 3.0))
            # Clamp Z to valid range to avoid validation error during search
            if Z < self.Z_MIN or Z > self.Z_MAX:
                # Return large residual with correct sign to guide solver
                if Z < self.Z_MIN:
                    return self._compute_P_so_kPa(self.Z_MIN) * 1000.0 - P_so
                else:
                    return self._compute_P_so_kPa(self.Z_MAX) * 1000.0 - P_so
            return self._compute_P_so_kPa(Z) * 1000.0 - P_so

        # Check that the target P_so is within the achievable range
        P_so_at_Z_min = self._compute_P_so_kPa(self.Z_MIN) * 1000.0
        P_so_at_Z_max = self._compute_P_so_kPa(self.Z_MAX) * 1000.0

        # For the given R, check the P_so range achievable within W bounds
        Z_at_W_min = R / (W_min ** (1.0 / 3.0))
        Z_at_W_max = R / (W_max ** (1.0 / 3.0))

        # Clamp Z values to valid range
        Z_at_W_min = np.clip(Z_at_W_min, self.Z_MIN, self.Z_MAX)
        Z_at_W_max = np.clip(Z_at_W_max, self.Z_MIN, self.Z_MAX)

        try:
            W_recovered = brentq(
                objective,
                W_min,
                W_max,
                rtol=tol,
                maxiter=200,
            )
        except ValueError as e:
            raise ValueError(
                f"Cannot invert P_so = {P_so:.2f} Pa at R = {R:.2f} m. "
                f"Target P_so may be outside achievable range for valid Z ∈ "
                f"[{self.Z_MIN}, {self.Z_MAX}]."
            ) from e

        return W_recovered


class DataGenerator:
    """Generate training/validation datasets for PINN models.

    Provides methods for generating Friedlander waveforms, synthetic sensor
    data, collocation points, and reference plate deflection solutions.
    """

    def generate_friedlander_waveform(
        self, params: BlastParameters, n_timesteps: int = 200
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate an analytical Friedlander waveform for given blast parameters.

        Computes the modified Friedlander equation:
            P(t) = P_so * (1 - t/t_plus) * exp(-b * t/t_plus)

        over uniformly spaced time points in [0, t_plus].

        Args:
            params: BlastParameters dataclass containing P_so, t_plus, and b.
            n_timesteps: Number of uniformly spaced time steps. Must be >= 200.

        Returns:
            Tuple of (t_array, P_array) where:
                t_array: 1-D numpy array of shape (n_timesteps,) with time values
                    uniformly spaced from 0 to t_plus.
                P_array: 1-D numpy array of shape (n_timesteps,) with overpressure
                    values computed from the Friedlander formula.

        Raises:
            ValueError: If n_timesteps < 200.
        """
        if n_timesteps < 200:
            raise ValueError(
                f"n_timesteps must be >= 200, got {n_timesteps}"
            )

        t_array = np.linspace(0.0, params.t_plus, n_timesteps)
        tau = t_array / params.t_plus  # normalized time t/t_plus
        P_array = params.P_so * (1.0 - tau) * np.exp(-params.b * tau)

        return t_array, P_array

    def generate_sensor_data(
        self,
        params: BlastParameters,
        n_sensors: int = 10,
        n_samples_per_sensor: int = 10,
        snr_db: float = 10.0,
    ) -> np.ndarray:
        """Generate noisy sensor observations from a Friedlander waveform.

        For each sensor, computes the clean Friedlander pressure at uniformly
        spaced time points over [0, t_plus], then adds Gaussian noise calibrated
        to the specified signal-to-noise ratio.

        Noise standard deviation is computed as:
            noise_std = signal_rms / (10^(snr_db / 20))
        where signal_rms = sqrt(mean(P^2)) over the clean signal.

        Args:
            params: BlastParameters containing P_so, t_plus, and b.
            n_sensors: Number of simulated sensors. Default 10.
            n_samples_per_sensor: Number of time samples per sensor. Default 10.
            snr_db: Signal-to-noise ratio in decibels. Default 10.0.

        Returns:
            Array of shape (n_sensors, n_samples_per_sensor, 2) where the last
            dimension is [time, noisy_pressure].
        """
        # Generate uniformly-spaced time points over [0, t_plus]
        t_points = np.linspace(0.0, params.t_plus, n_samples_per_sensor)

        # Compute clean Friedlander pressure at each time point
        tau = t_points / params.t_plus  # normalized time
        clean_pressure = params.P_so * (1.0 - tau) * np.exp(-params.b * tau)

        # Compute noise standard deviation from SNR
        signal_rms = np.sqrt(np.mean(clean_pressure ** 2))
        noise_std = signal_rms / (10.0 ** (snr_db / 20.0))

        # Build output array: (n_sensors, n_samples_per_sensor, 2)
        result = np.zeros((n_sensors, n_samples_per_sensor, 2))

        for i in range(n_sensors):
            noise = np.random.normal(0.0, noise_std, n_samples_per_sensor)
            result[i, :, 0] = t_points
            result[i, :, 1] = clean_pressure + noise

        return result

    def generate_collocation_points(
        self,
        domain_bounds: Dict[str, Tuple[float, float]],
        n_points: int = 1000,
    ) -> np.ndarray:
        """Generate collocation points via Latin Hypercube Sampling.

        Samples n_points in a unit hypercube using scipy's LatinHypercube
        sampler, then scales each dimension to its specified domain bounds.

        Args:
            domain_bounds: Dictionary mapping dimension names to (min, max) tuples.
                Example: {"x": (0, 1), "y": (0, 1), "t": (0, 0.01)}
            n_points: Number of collocation points to generate. Default 1000.

        Returns:
            Array of shape (n_points, n_dims) with samples scaled to the
            specified domain bounds. Dimension order follows the iteration
            order of domain_bounds (insertion order for Python 3.7+).
        """
        n_dims = len(domain_bounds)

        # Create Latin Hypercube sampler and generate unit samples
        sampler = LatinHypercube(d=n_dims)
        unit_samples = sampler.random(n=n_points)  # shape: (n_points, n_dims)

        # Scale from [0, 1]^d to domain bounds
        bounds_list = list(domain_bounds.values())
        for dim_idx, (lo, hi) in enumerate(bounds_list):
            unit_samples[:, dim_idx] = lo + unit_samples[:, dim_idx] * (hi - lo)

        return unit_samples

    def generate_plate_reference(
        self,
        plate_params: PlateParameters,
        blast_params: BlastParameters,
        nx: int = 50,
        ny: int = 50,
        nt: int = 100,
        n_series_terms: int = 50,
    ) -> np.ndarray:
        """Navier double-series analytical solution for simply-supported plate.

        Computes the transverse deflection w(x, y, t) of a simply-supported
        rectangular plate subjected to uniform blast pressure loading using the
        Navier (double Fourier sine series) method.

        The solution expands the deflection as:
            w(x, y, t) = Σ_m Σ_n q_mn(t) * sin(mπx/a) * sin(nπy/b)

        where q_mn(t) is obtained via the Duhamel integral for each mode:
            q_mn(t) = (1 / (ρh ω_mn)) ∫₀ᵗ P_mn(τ) sin(ω_mn(t-τ)) dτ

        The loading coefficients for uniform pressure are:
            P_mn = 16 * P(t) / (m * n * π²)  for m, n odd; 0 otherwise.

        Natural frequencies:
            ω_mn = π² * ((m/a)² + (n/b)²) * sqrt(D / (ρh))

        Flexural rigidity:
            D = E * h³ / (12 * (1 - ν²))

        The series is truncated when the relative difference between the last
        two partial sums is less than 0.1%.

        Args:
            plate_params: PlateParameters with geometry and material properties.
            blast_params: BlastParameters providing the dynamic pressure loading.
            nx: Number of spatial grid points in x-direction. Default 50.
            ny: Number of spatial grid points in y-direction. Default 50.
            nt: Number of time steps. Default 100.
            n_series_terms: Maximum number of series terms (m, n) to include.
                Default 50.

        Returns:
            Array of shape (nx, ny, nt) containing the deflection field w(x, y, t)
            in meters.
        """
        a = plate_params.a
        b = plate_params.b_dim
        h = plate_params.h
        E = plate_params.E
        rho = plate_params.rho
        nu = plate_params.nu

        # Flexural rigidity
        D = E * h**3 / (12.0 * (1.0 - nu**2))

        # Spatial and temporal grids
        x = np.linspace(0.0, a, nx)
        y = np.linspace(0.0, b, ny)
        # Temporal domain [0, 2*t_plus] as specified in requirement 3.1
        t_end = 2.0 * blast_params.t_plus
        t = np.linspace(0.0, t_end, nt)
        dt = t[1] - t[0] if nt > 1 else t_end

        # Compute the Friedlander pressure time history (uniform loading)
        # P(t) = P_so * (1 - t/t_plus) * exp(-b * t/t_plus) for t <= t_plus
        # P(t) = 0 for t > t_plus
        P_so = blast_params.P_so
        t_plus = blast_params.t_plus
        b_decay = blast_params.b

        tau_norm = t / t_plus  # normalized time
        P_t = np.where(
            t <= t_plus,
            P_so * (1.0 - tau_norm) * np.exp(-b_decay * tau_norm),
            0.0,
        )

        # Initialize deflection field
        w = np.zeros((nx, ny, nt))

        # Convergence tolerance for series truncation
        convergence_tol = 1e-3  # 0.1% relative difference

        # Precompute sine basis functions for all odd m, n
        # Only odd terms contribute (even terms have zero loading coefficient)
        odd_indices = list(range(1, 2 * n_series_terms, 2))  # 1, 3, 5, ...

        # Precompute sin(mπx/a) for all odd m
        sin_mx = {}
        for m in odd_indices:
            sin_mx[m] = np.sin(m * np.pi * x / a)

        # Precompute sin(nπy/b) for all odd n
        sin_ny = {}
        for n in odd_indices:
            sin_ny[n] = np.sin(n * np.pi * y / b)

        # Compute modal responses via Duhamel integral
        # Track partial sums for convergence check
        prev_w = np.zeros((nx, ny, nt))

        # We iterate over modes in order of increasing (m² + n²) to get
        # dominant modes first, but for simplicity iterate m, n in order
        # and check convergence based on the contribution of each "shell"
        # of modes.

        # Instead, iterate in shells: for each term_idx, add contributions
        # from modes where max(m_idx, n_idx) == term_idx
        converged = False

        for term_idx in range(len(odd_indices)):
            if term_idx >= 2:
                # Check convergence: compare current sum to previous
                max_current = np.max(np.abs(w))
                if max_current > 0:
                    max_diff = np.max(np.abs(w - prev_w))
                    rel_diff = max_diff / max_current
                    if rel_diff < convergence_tol:
                        converged = True
                        break

            # Save current state before adding new modes
            prev_w = w.copy()

            m = odd_indices[term_idx]

            for n_idx in range(term_idx + 1):
                n = odd_indices[n_idx]
                self._add_mode_contribution(
                    w, m, n, a, b, D, rho, h, P_t, t, dt,
                    sin_mx[m], sin_ny[n],
                )

            n = odd_indices[term_idx]

            for m_idx in range(term_idx):
                m_inner = odd_indices[m_idx]
                self._add_mode_contribution(
                    w, m_inner, n, a, b, D, rho, h, P_t, t, dt,
                    sin_mx[m_inner], sin_ny[n],
                )

        return w

    def _add_mode_contribution(
        self,
        w: np.ndarray,
        m: int,
        n: int,
        a: float,
        b: float,
        D: float,
        rho: float,
        h: float,
        P_t: np.ndarray,
        t: np.ndarray,
        dt: float,
        sin_mx_m: np.ndarray,
        sin_ny_n: np.ndarray,
    ) -> None:
        """Add the (m, n) mode contribution to the deflection field in-place.

        Computes the temporal response q_mn(t) via the Duhamel integral and
        adds the modal contribution to w.

        Args:
            w: Deflection array of shape (nx, ny, nt), modified in-place.
            m: Mode number in x-direction (odd integer).
            n: Mode number in y-direction (odd integer).
            a: Plate length (m).
            b: Plate width (m).
            D: Flexural rigidity (N·m).
            rho: Density (kg/m³).
            h: Thickness (m).
            P_t: Pressure time history array of shape (nt,).
            t: Time array of shape (nt,).
            dt: Time step size.
            sin_mx_m: Precomputed sin(mπx/a) array of shape (nx,).
            sin_ny_n: Precomputed sin(nπy/b) array of shape (ny,).
        """
        # Natural frequency for mode (m, n)
        omega_mn = (np.pi**2) * ((m / a)**2 + (n / b)**2) * np.sqrt(D / (rho * h))

        # Loading coefficient for uniform pressure (only odd m, n contribute)
        # P_mn(t) = 16 * P(t) / (m * n * π²)
        coeff = 16.0 / (m * n * np.pi**2)

        # Compute q_mn(t) via Duhamel integral using cumulative trapezoidal rule
        # q_mn(t) = (1 / (ρh ω_mn)) ∫₀ᵗ P_mn(τ) sin(ω_mn(t-τ)) dτ
        # = coeff / (ρh ω_mn) ∫₀ᵗ P(τ) sin(ω_mn(t-τ)) dτ
        nt = len(t)
        q_mn = np.zeros(nt)

        # Efficient computation: for each time step k,
        # q_mn(t_k) = coeff / (ρh ω_mn) * Σ_{j=0}^{k} P(t_j) * sin(ω_mn*(t_k - t_j)) * dt
        # Using trapezoidal rule
        prefactor = coeff / (rho * h * omega_mn)

        # Vectorized Duhamel integral using convolution approach
        # sin(ω_mn * (t_k - t_j)) for all k, j pairs is expensive for large nt,
        # so use the recursive relation or direct summation with trapezoidal rule
        for k in range(1, nt):
            # Trapezoidal integration: ∫₀ᵗₖ P(τ) sin(ω(tₖ-τ)) dτ
            # Time differences: t_k - t_j for j = 0, ..., k
            t_diff = t[k] - t[:k + 1]
            integrand = P_t[:k + 1] * np.sin(omega_mn * t_diff)
            q_mn[k] = prefactor * np.trapz(integrand, dx=dt)

        # Add spatial contribution: w += q_mn(t) * sin(mπx/a) * sin(nπy/b)
        # Shape: (nx,) outer (ny,) outer (nt,) = (nx, ny, nt)
        spatial = np.outer(sin_mx_m, sin_ny_n)  # (nx, ny)
        w += spatial[:, :, np.newaxis] * q_mn[np.newaxis, np.newaxis, :]
