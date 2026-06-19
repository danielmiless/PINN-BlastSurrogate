"""Unit tests for the Streamlit dashboard logic (src/app.py).

Tests the non-Streamlit logic: constants, validation, formatting,
and state management without requiring a running Streamlit server.

Validates: Requirements 7.1, 7.5, 7.6, 7.7
"""

import os
from unittest.mock import patch, MagicMock

import pytest


class MockSessionState(dict):
    """Mock Streamlit session_state that supports both dict and attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(key)


class TestSliderRangeConstants:
    """Test that slider configuration constants match Requirement 7.1.

    Requirement 7.1: Slider controls for W (1-1000 kg, step 1),
    R (1-100 m, step 0.5), h (2-50 mm, step 1 mm).
    """

    def test_charge_weight_slider_min(self):
        from src.app import W_MIN
        assert W_MIN == 1

    def test_charge_weight_slider_max(self):
        from src.app import W_MAX
        assert W_MAX == 1000

    def test_charge_weight_slider_step(self):
        from src.app import W_STEP
        assert W_STEP == 1

    def test_standoff_distance_slider_min(self):
        from src.app import R_MIN
        assert R_MIN == 1.0

    def test_standoff_distance_slider_max(self):
        from src.app import R_MAX
        assert R_MAX == 100.0

    def test_standoff_distance_slider_step(self):
        from src.app import R_STEP
        assert R_STEP == 0.5

    def test_plate_thickness_slider_min_mm(self):
        from src.app import H_MIN_MM
        assert H_MIN_MM == 2

    def test_plate_thickness_slider_max_mm(self):
        from src.app import H_MAX_MM
        assert H_MAX_MM == 50

    def test_plate_thickness_slider_step_mm(self):
        from src.app import H_STEP_MM
        assert H_STEP_MM == 1


class TestCSVValidationConstants:
    """Test CSV upload constraints match Requirement 7.5.

    Requirement 7.5: Max 10 sensor channels, max 5 MB file size.
    """

    def test_max_sensor_columns(self):
        from src.app import MAX_SENSOR_COLUMNS
        assert MAX_SENSOR_COLUMNS == 10

    def test_max_file_size_mb(self):
        from src.app import MAX_FILE_SIZE_MB
        assert MAX_FILE_SIZE_MB == 5

    def test_max_file_size_bytes_calculation(self):
        from src.app import MAX_FILE_SIZE_MB, MAX_FILE_SIZE_BYTES
        assert MAX_FILE_SIZE_BYTES == MAX_FILE_SIZE_MB * 1024 * 1024


class TestModelAvailability:
    """Test model availability checking logic (Requirement 7.6).

    Requirement 7.6: If model files not found, display error with
    missing file paths.
    """

    @patch("src.app.st")
    def test_all_models_present(self, mock_st):
        """When all checkpoint files exist, returns (True, [])."""
        mock_st.session_state = MockSessionState()
        with patch("os.path.isfile", return_value=True):
            from src.app import BlastDashboard
            dashboard = BlastDashboard()
            all_available, missing = dashboard.validate_model_availability()
            assert all_available is True
            assert missing == []

    @patch("src.app.st")
    def test_all_models_missing(self, mock_st):
        """When no checkpoint files exist, returns (False, [...all paths...])."""
        mock_st.session_state = MockSessionState()
        with patch("os.path.isfile", return_value=False):
            from src.app import BlastDashboard, FORWARD_MODEL_PATH, PLATE_MODEL_PATH, INVERSE_MODEL_PATH
            dashboard = BlastDashboard()
            all_available, missing = dashboard.validate_model_availability()
            assert all_available is False
            assert FORWARD_MODEL_PATH in missing
            assert PLATE_MODEL_PATH in missing
            assert INVERSE_MODEL_PATH in missing
            assert len(missing) == 3

    @patch("src.app.st")
    def test_only_inverse_missing(self, mock_st):
        """When only inverse model is missing, returns (False, [inverse_path])."""
        mock_st.session_state = MockSessionState()
        from src.app import FORWARD_MODEL_PATH, PLATE_MODEL_PATH, INVERSE_MODEL_PATH

        def selective_isfile(path):
            return path != INVERSE_MODEL_PATH

        with patch("os.path.isfile", side_effect=selective_isfile):
            from src.app import BlastDashboard
            dashboard = BlastDashboard()
            all_available, missing = dashboard.validate_model_availability()
            assert all_available is False
            assert INVERSE_MODEL_PATH in missing
            assert FORWARD_MODEL_PATH not in missing
            assert len(missing) == 1

    @patch("src.app.st")
    def test_forward_and_plate_missing(self, mock_st):
        """When forward and plate models missing, returns (False, [...])."""
        mock_st.session_state = MockSessionState()
        from src.app import FORWARD_MODEL_PATH, PLATE_MODEL_PATH, INVERSE_MODEL_PATH

        def selective_isfile(path):
            return path == INVERSE_MODEL_PATH

        with patch("os.path.isfile", side_effect=selective_isfile):
            from src.app import BlastDashboard
            dashboard = BlastDashboard()
            all_available, missing = dashboard.validate_model_availability()
            assert all_available is False
            assert FORWARD_MODEL_PATH in missing
            assert PLATE_MODEL_PATH in missing
            assert INVERSE_MODEL_PATH not in missing
            assert len(missing) == 2


class TestClearOutputs:
    """Test mode switching clears state (Requirement 7.7).

    Requirement 7.7: Switching modes clears all previous prediction
    outputs and resets visualizations.
    """

    @patch("src.app.st")
    def test_clear_outputs_removes_all_keys(self, mock_st):
        """_clear_outputs removes all prediction-related keys from session state."""
        # Set up a mock session_state dict with prediction outputs
        mock_session = MockSessionState({
            "forward_result": "some_data",
            "plate_result": "some_data",
            "inverse_result": "some_data",
            "waveform_fig": "fig_obj",
            "heatmap_fig": "fig_obj",
            "comparison_fig": "fig_obj",
            "P_so_display": 100000.0,
            "t_plus_display": 0.005,
            "max_deflection_display": 2.5,
            "W_recovered": 50.0,
            "unrelated_key": "should_remain",
        })
        mock_st.session_state = mock_session

        with patch("os.path.isfile", return_value=True):
            from src.app import BlastDashboard
            dashboard = BlastDashboard()
            dashboard._clear_outputs()

        # All prediction keys should be removed
        assert "forward_result" not in mock_st.session_state
        assert "plate_result" not in mock_st.session_state
        assert "inverse_result" not in mock_st.session_state
        assert "waveform_fig" not in mock_st.session_state
        assert "heatmap_fig" not in mock_st.session_state
        assert "comparison_fig" not in mock_st.session_state
        assert "P_so_display" not in mock_st.session_state
        assert "t_plus_display" not in mock_st.session_state
        assert "max_deflection_display" not in mock_st.session_state
        assert "W_recovered" not in mock_st.session_state

        # Unrelated keys should remain
        assert "unrelated_key" in mock_st.session_state
        assert mock_st.session_state["unrelated_key"] == "should_remain"

    @patch("src.app.st")
    def test_clear_outputs_no_error_when_keys_absent(self, mock_st):
        """_clear_outputs does not raise when prediction keys don't exist."""
        mock_st.session_state = MockSessionState({"some_other_key": 42})

        with patch("os.path.isfile", return_value=True):
            from src.app import BlastDashboard
            dashboard = BlastDashboard()
            # Should not raise any exception
            dashboard._clear_outputs()

        assert "some_other_key" in mock_st.session_state


class TestFormatSigFigs:
    """Test the _format_sig_figs utility function."""

    def test_format_zero(self):
        from src.app import _format_sig_figs
        assert _format_sig_figs(0) == "0.00"

    def test_format_large_number_3_sig_figs(self):
        from src.app import _format_sig_figs
        result = _format_sig_figs(123456.789, 3)
        assert result == "1.23e+05"

    def test_format_small_number_3_sig_figs(self):
        from src.app import _format_sig_figs
        result = _format_sig_figs(0.001234, 3)
        assert result == "0.00123"

    def test_format_medium_number_3_sig_figs(self):
        from src.app import _format_sig_figs
        result = _format_sig_figs(45.678, 3)
        assert result == "45.7"

    def test_format_with_4_sig_figs(self):
        from src.app import _format_sig_figs
        result = _format_sig_figs(123.456, 4)
        assert result == "123.5"

    def test_format_negative_number(self):
        from src.app import _format_sig_figs
        # Negative values shouldn't occur for blast params, but function
        # should still handle them gracefully
        result = _format_sig_figs(-5.678, 3)
        assert result == "-5.68"

    def test_format_exact_integer(self):
        from src.app import _format_sig_figs
        result = _format_sig_figs(100.0, 3)
        assert result == "100"


class TestCheckpointPaths:
    """Test that checkpoint path constants are defined correctly."""

    def test_forward_model_path(self):
        from src.app import FORWARD_MODEL_PATH
        assert FORWARD_MODEL_PATH == "checkpoints/forward_model.pt"

    def test_plate_model_path(self):
        from src.app import PLATE_MODEL_PATH
        assert PLATE_MODEL_PATH == "checkpoints/plate_model.pt"

    def test_inverse_model_path(self):
        from src.app import INVERSE_MODEL_PATH
        assert INVERSE_MODEL_PATH == "checkpoints/inverse_model.pt"
