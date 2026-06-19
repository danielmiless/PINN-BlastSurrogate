"""Unit tests for src/visualize.py — BlastVisualizer visualization module."""

import shutil

import numpy as np
import pytest
from matplotlib.figure import Figure
import plotly.graph_objects as go

from src.visualize import BlastVisualizer


HAS_FFMPEG = shutil.which("ffmpeg") is not None


@pytest.fixture
def visualizer():
    """Create a BlastVisualizer instance."""
    return BlastVisualizer()


@pytest.fixture
def small_field():
    """Create a small 10x10x5 synthetic field for animation tests."""
    nx, ny, nt = 10, 10, 5
    field = np.random.rand(nx, ny, nt).astype(np.float64)
    t_array = np.linspace(0, 0.01, nt)
    return field, t_array


# ---------------------------------------------------------------------------
# animate_pressure_field tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
class TestAnimatePressureField:
    """Tests for BlastVisualizer.animate_pressure_field."""

    def test_creates_mp4_at_specified_path(self, visualizer, small_field, tmp_path):
        """Verify animate_pressure_field creates an MP4 file at the output path."""
        P_field, t_array = small_field
        output_path = str(tmp_path / "pressure_test.mp4")

        result = visualizer.animate_pressure_field(
            P_field, t_array, fps=10, output_path=output_path
        )

        assert result == output_path
        assert (tmp_path / "pressure_test.mp4").exists()
        assert (tmp_path / "pressure_test.mp4").stat().st_size > 0


# ---------------------------------------------------------------------------
# animate_deflection_field tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
class TestAnimateDeflectionField:
    """Tests for BlastVisualizer.animate_deflection_field."""

    def test_creates_mp4_at_specified_path(self, visualizer, small_field, tmp_path):
        """Verify animate_deflection_field creates an MP4 file at the output path."""
        w_field, t_array = small_field
        output_path = str(tmp_path / "deflection_test.mp4")

        result = visualizer.animate_deflection_field(
            w_field, t_array, fps=10, output_path=output_path
        )

        assert result == output_path
        assert (tmp_path / "deflection_test.mp4").exists()
        assert (tmp_path / "deflection_test.mp4").stat().st_size > 0


# ---------------------------------------------------------------------------
# plot_waveform_comparison tests
# ---------------------------------------------------------------------------


class TestPlotWaveformComparison:
    """Tests for BlastVisualizer.plot_waveform_comparison."""

    def test_returns_figure_with_correct_axis_labels(self, visualizer):
        """Verify the returned Figure has 'Time (s)' x-label and 'Overpressure (Pa)' y-label."""
        t = np.linspace(0, 0.01, 50)
        pinn_P = np.sin(t * 1000) * 1e5
        analytical_P = np.cos(t * 1000) * 1e5

        fig = visualizer.plot_waveform_comparison(t, pinn_P, analytical_P)

        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Time (s)"
        assert ax.get_ylabel() == "Overpressure (Pa)"

    def test_figure_has_legend_with_correct_labels(self, visualizer):
        """Verify the Figure legend contains 'PINN Prediction' and 'Analytical' entries."""
        t = np.linspace(0, 0.01, 50)
        pinn_P = np.sin(t * 1000) * 1e5
        analytical_P = np.cos(t * 1000) * 1e5

        fig = visualizer.plot_waveform_comparison(t, pinn_P, analytical_P)

        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None
        legend_texts = [text.get_text() for text in legend.get_texts()]
        assert "PINN Prediction" in legend_texts
        # The analytical label contains "Analytical"
        assert any("Analytical" in label for label in legend_texts)


# ---------------------------------------------------------------------------
# export_html tests
# ---------------------------------------------------------------------------


class TestExportHtml:
    """Tests for BlastVisualizer.export_html."""

    def test_creates_html_with_plotly_and_playback_controls(self, visualizer, tmp_path):
        """Verify export_html creates an HTML file containing 'plotly' and playback content."""
        # Create a simple Plotly figure with frames for playback controls
        frames = [
            go.Frame(data=[go.Scatter(y=[i, i + 1, i + 2])], name=f"frame_{i}")
            for i in range(3)
        ]
        fig = go.Figure(
            data=[go.Scatter(y=[0, 1, 2])],
            frames=frames,
        )

        output_path = str(tmp_path / "test_output.html")
        result = visualizer.export_html(fig, output_path)

        assert result == output_path
        assert (tmp_path / "test_output.html").exists()

        html_content = (tmp_path / "test_output.html").read_text()
        # Should contain plotly.js library
        assert "plotly" in html_content.lower()
        # Should contain playback-related controls (Play/Pause buttons)
        assert "Play" in html_content
        assert "Pause" in html_content
