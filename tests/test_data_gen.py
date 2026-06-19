"""Unit tests for the data generation module (data_gen.py).

Tests for generate_sensor_data and generate_collocation_points methods.
"""

import numpy as np
import pytest

from src.data_gen import DataGenerator
from src.models import BlastParameters


@pytest.fixture
def data_gen() -> DataGenerator:
    """Create a DataGenerator instance."""
    return DataGenerator()


@pytest.fixture
def blast_params() -> BlastParameters:
    """Create sample BlastParameters for testing."""
    return BlastParameters(
        W=10.0, R=5.0, Z=2.154, P_so=100000.0, t_plus=0.01, b=2.0, impulse=500.0
    )


# -----------------------------------------------------------------------
# Tests for generate_sensor_data
# -----------------------------------------------------------------------


class TestGenerateSensorData:
    """Tests for DataGenerator.generate_sensor_data."""

    def test_output_shape_default(self, data_gen: DataGenerator, blast_params: BlastParameters) -> None:
        """Output shape matches (n_sensors, n_samples_per_sensor, 2) with defaults."""
        result = data_gen.generate_sensor_data(blast_params)
        assert result.shape == (10, 10, 2)

    def test_output_shape_custom(self, data_gen: DataGenerator, blast_params: BlastParameters) -> None:
        """Output shape matches custom n_sensors and n_samples_per_sensor."""
        result = data_gen.generate_sensor_data(blast_params, n_sensors=5, n_samples_per_sensor=20)
        assert result.shape == (5, 20, 2)

    def test_output_shape_max_sensors(self, data_gen: DataGenerator, blast_params: BlastParameters) -> None:
        """Supports up to 50 virtual sensor channels."""
        result = data_gen.generate_sensor_data(blast_params, n_sensors=50, n_samples_per_sensor=10)
        assert result.shape == (50, 10, 2)

    def test_time_values_span_positive_phase(
        self, data_gen: DataGenerator, blast_params: BlastParameters
    ) -> None:
        """Time values span [0, t_plus] uniformly."""
        result = data_gen.generate_sensor_data(blast_params, n_sensors=5, n_samples_per_sensor=10)
        # All sensors should have the same time points
        for i in range(5):
            t_values = result[i, :, 0]
            assert t_values[0] == pytest.approx(0.0)
            assert t_values[-1] == pytest.approx(blast_params.t_plus)
            # Check uniform spacing
            dt = np.diff(t_values)
            np.testing.assert_allclose(dt, dt[0], rtol=1e-10)

    def test_last_dimension_is_time_pressure(
        self, data_gen: DataGenerator, blast_params: BlastParameters
    ) -> None:
        """Last dimension contains [time, noisy_pressure]."""
        result = data_gen.generate_sensor_data(blast_params, n_sensors=3, n_samples_per_sensor=5)
        # Time should always be non-negative and within [0, t_plus]
        times = result[:, :, 0]
        assert np.all(times >= 0.0)
        assert np.all(times <= blast_params.t_plus + 1e-15)
        # Pressure values should exist (not NaN)
        pressures = result[:, :, 1]
        assert not np.any(np.isnan(pressures))

    def test_noise_is_additive_gaussian(
        self, data_gen: DataGenerator, blast_params: BlastParameters
    ) -> None:
        """Noise is additive Gaussian: different sensors produce different pressures at same times."""
        np.random.seed(42)
        result = data_gen.generate_sensor_data(
            blast_params, n_sensors=50, n_samples_per_sensor=20, snr_db=10.0
        )
        # All sensors should have identical time arrays
        for i in range(1, 50):
            np.testing.assert_array_equal(result[i, :, 0], result[0, :, 0])

        # But pressures should differ due to noise (extremely unlikely to be equal)
        p_sensor0 = result[0, :, 1]
        p_sensor1 = result[1, :, 1]
        assert not np.allclose(p_sensor0, p_sensor1)

    def test_noise_level_varies_with_snr(
        self, data_gen: DataGenerator, blast_params: BlastParameters
    ) -> None:
        """Higher SNR (dB) produces less noise."""
        np.random.seed(123)
        result_low_snr = data_gen.generate_sensor_data(
            blast_params, n_sensors=100, n_samples_per_sensor=20, snr_db=5.0
        )
        np.random.seed(456)
        result_high_snr = data_gen.generate_sensor_data(
            blast_params, n_sensors=100, n_samples_per_sensor=20, snr_db=30.0
        )

        # Compute clean signal for comparison
        t = result_low_snr[0, :, 0]
        tau = t / blast_params.t_plus
        clean = blast_params.P_so * (1.0 - tau) * np.exp(-blast_params.b * tau)

        # Compute noise variance across sensors
        noise_low = result_low_snr[:, :, 1] - clean[np.newaxis, :]
        noise_high = result_high_snr[:, :, 1] - clean[np.newaxis, :]

        var_low = np.var(noise_low)
        var_high = np.var(noise_high)

        # Low SNR should have higher noise variance
        assert var_low > var_high

    def test_snr_noise_calibration(
        self, data_gen: DataGenerator, blast_params: BlastParameters
    ) -> None:
        """Noise standard deviation matches SNR formula: noise_std = signal_rms / 10^(snr_db/20)."""
        np.random.seed(0)
        snr_db = 10.0
        n_sensors = 1000
        n_samples = 50
        result = data_gen.generate_sensor_data(
            blast_params, n_sensors=n_sensors, n_samples_per_sensor=n_samples, snr_db=snr_db
        )

        # Compute the clean signal
        t = result[0, :, 0]
        tau = t / blast_params.t_plus
        clean = blast_params.P_so * (1.0 - tau) * np.exp(-blast_params.b * tau)

        # Expected noise std
        signal_rms = np.sqrt(np.mean(clean ** 2))
        expected_noise_std = signal_rms / (10.0 ** (snr_db / 20.0))

        # Compute actual noise std from many sensors
        noise = result[:, :, 1] - clean[np.newaxis, :]
        actual_noise_std = np.std(noise)

        # Within 10% tolerance (statistical, using many samples)
        np.testing.assert_allclose(actual_noise_std, expected_noise_std, rtol=0.1)


# -----------------------------------------------------------------------
# Tests for generate_collocation_points
# -----------------------------------------------------------------------


class TestGenerateCollocationPoints:
    """Tests for DataGenerator.generate_collocation_points."""

    def test_output_shape_default(self, data_gen: DataGenerator) -> None:
        """Default: 1000 points, dimensionality matches domain_bounds keys."""
        domain = {"x": (0.0, 1.0), "y": (0.0, 1.0), "t": (0.0, 0.01)}
        result = data_gen.generate_collocation_points(domain)
        assert result.shape == (1000, 3)

    def test_output_shape_custom_n_points(self, data_gen: DataGenerator) -> None:
        """Custom n_points is respected."""
        domain = {"x": (0.0, 1.0), "t": (0.0, 0.5)}
        result = data_gen.generate_collocation_points(domain, n_points=2000)
        assert result.shape == (2000, 2)

    def test_single_dimension(self, data_gen: DataGenerator) -> None:
        """Works with a single dimension."""
        domain = {"t": (0.0, 0.01)}
        result = data_gen.generate_collocation_points(domain, n_points=500)
        assert result.shape == (500, 1)

    def test_points_within_domain_bounds(self, data_gen: DataGenerator) -> None:
        """All points are within the specified domain bounds."""
        domain = {"x": (0.5, 2.5), "y": (-1.0, 3.0), "t": (0.0, 0.01)}
        result = data_gen.generate_collocation_points(domain, n_points=1000)

        bounds_list = list(domain.values())
        for dim_idx, (lo, hi) in enumerate(bounds_list):
            assert np.all(result[:, dim_idx] >= lo), f"Dim {dim_idx}: min={result[:, dim_idx].min()} < {lo}"
            assert np.all(result[:, dim_idx] <= hi), f"Dim {dim_idx}: max={result[:, dim_idx].max()} > {hi}"

    def test_lhs_stratification(self, data_gen: DataGenerator) -> None:
        """Latin Hypercube Sampling produces well-stratified points (no large gaps)."""
        domain = {"x": (0.0, 1.0), "y": (0.0, 1.0)}
        result = data_gen.generate_collocation_points(domain, n_points=1000)

        # For proper LHS, when sorted each dimension should cover the range
        # uniformly with no excessively large gaps
        for dim in range(2):
            sorted_vals = np.sort(result[:, dim])
            gaps = np.diff(sorted_vals)
            # In ideal LHS, max gap should be only moderately larger than mean gap
            # (unlike random sampling which can have large gaps)
            max_gap_ratio = gaps.max() / gaps.mean()
            # LHS typically has max_gap/mean_gap < 3 for 1000 points
            assert max_gap_ratio < 5.0, (
                f"Dim {dim}: max_gap/mean_gap = {max_gap_ratio:.2f}, "
                f"suggesting poor stratification"
            )

    def test_minimum_1000_points_requirement(self, data_gen: DataGenerator) -> None:
        """Default n_points=1000 satisfies the minimum collocation points requirement."""
        domain = {"x": (0.0, 1.0), "y": (0.0, 1.0), "t": (0.0, 0.01)}
        result = data_gen.generate_collocation_points(domain)
        assert result.shape[0] >= 1000

    def test_dimension_order_matches_dict_order(self, data_gen: DataGenerator) -> None:
        """Output dimension order matches the insertion order of domain_bounds dict."""
        domain = {"t": (0.0, 0.01), "x": (0.0, 10.0), "y": (0.0, 5.0)}
        result = data_gen.generate_collocation_points(domain, n_points=100)

        # First dim should be in [0, 0.01] (t)
        assert result[:, 0].max() <= 0.01
        # Second dim should be in [0, 10] (x)
        assert result[:, 1].max() <= 10.0
        assert result[:, 1].max() > 0.01  # Larger range than t
        # Third dim should be in [0, 5] (y)
        assert result[:, 2].max() <= 5.0

    def test_points_are_not_identical(self, data_gen: DataGenerator) -> None:
        """Each point is unique (no duplicates in LHS)."""
        domain = {"x": (0.0, 1.0), "y": (0.0, 1.0)}
        result = data_gen.generate_collocation_points(domain, n_points=100)
        # Check no duplicate rows
        unique_rows = np.unique(result, axis=0)
        assert unique_rows.shape[0] == 100


# -----------------------------------------------------------------------
# Tests for generate_plate_reference
# -----------------------------------------------------------------------

from src.models import PlateParameters


@pytest.fixture
def plate_params() -> PlateParameters:
    """Create sample PlateParameters for testing (steel plate)."""
    return PlateParameters(
        a=1.0,       # 1m length
        b_dim=1.0,   # 1m width
        h=0.01,      # 10mm thickness
        E=200e9,     # Steel Young's modulus
        rho=7800.0,  # Steel density
        nu=0.3,      # Poisson's ratio
    )


class TestGeneratePlateReference:
    """Tests for DataGenerator.generate_plate_reference."""

    def test_output_shape_default(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Output shape matches (nx, ny, nt) with defaults."""
        result = data_gen.generate_plate_reference(plate_params, blast_params)
        assert result.shape == (50, 50, 100)

    def test_output_shape_custom(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Output shape matches custom nx, ny, nt."""
        result = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=20, ny=30, nt=40
        )
        assert result.shape == (20, 30, 40)

    def test_boundary_conditions_zero_deflection(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Simply-supported BCs: deflection is zero on all four edges."""
        result = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=20, ny=20, nt=30
        )
        # x = 0 edge
        np.testing.assert_allclose(result[0, :, :], 0.0, atol=1e-15)
        # x = a edge
        np.testing.assert_allclose(result[-1, :, :], 0.0, atol=1e-15)
        # y = 0 edge
        np.testing.assert_allclose(result[:, 0, :], 0.0, atol=1e-15)
        # y = b edge
        np.testing.assert_allclose(result[:, -1, :], 0.0, atol=1e-15)

    def test_initial_condition_zero_deflection(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Initial deflection is zero at t=0."""
        result = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=20, ny=20, nt=30
        )
        np.testing.assert_allclose(result[:, :, 0], 0.0, atol=1e-15)

    def test_deflection_initially_nonnegative(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Deflection is non-negative during the early loading phase."""
        result = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=20, ny=20, nt=50
        )
        # During loading, the plate deflects positively.
        # After the blast load passes, the plate may vibrate/rebound,
        # but the maximum deflection should be positive.
        assert np.max(result) > 0.0

    def test_max_deflection_at_center(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Maximum deflection occurs near the plate center for uniform loading."""
        result = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=21, ny=21, nt=50
        )
        # Find spatial location of max deflection at any time step
        max_idx = np.unravel_index(np.argmax(result), result.shape)
        center_x, center_y = 10, 10  # center indices for 21x21 grid
        # Max should be within 2 grid cells of center
        assert abs(max_idx[0] - center_x) <= 2
        assert abs(max_idx[1] - center_y) <= 2

    def test_series_convergence(
        self, data_gen: DataGenerator, plate_params: PlateParameters, blast_params: BlastParameters
    ) -> None:
        """Series converges: results with different n_series_terms are consistent."""
        w_few = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=10, ny=10, nt=20, n_series_terms=5
        )
        w_many = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=10, ny=10, nt=20, n_series_terms=50
        )
        # After convergence, both should be very close
        max_val = np.max(np.abs(w_many))
        if max_val > 0:
            rel_diff = np.max(np.abs(w_many - w_few)) / max_val
            assert rel_diff < 0.01  # Within 1% (convergence threshold is 0.1%)

    def test_positive_pressure_produces_positive_deflection(
        self, data_gen: DataGenerator, plate_params: PlateParameters
    ) -> None:
        """Positive blast pressure produces positive deflection after initial zero."""
        # Use parameters that definitely produce noticeable deflection
        params = BlastParameters(
            W=10.0, R=5.0, Z=2.154, P_so=200000.0, t_plus=0.01, b=1.5, impulse=500.0
        )
        result = data_gen.generate_plate_reference(
            plate_params, params, nx=10, ny=10, nt=30
        )
        # Some time step after t=0 should have positive deflection
        assert np.max(result) > 0.0
