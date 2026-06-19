"""Unit tests for the InlineVisualizer class (src/notebook_viz.py).

Tests cover:
- Each plot method returns a valid matplotlib Figure in notebook mode
- PNG file creation in non-notebook mode
- ValueError raised for empty arrays

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5
"""

from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

from src.notebook_viz import InlineVisualizer


@pytest.fixture
def viz() -> InlineVisualizer:
    """Create an InlineVisualizer instance."""
    return InlineVisualizer()


@pytest.fixture
def sample_time() -> np.ndarray:
    """Sample time array in seconds."""
    return np.linspace(0, 0.01, 50)


@pytest.fixture
def sample_pressure() -> np.ndarray:
    """Sample overpressure array in Pascals."""
    t = np.linspace(0, 0.01, 50)
    return 1e5 * np.exp(-500 * t) * (1 - t / 0.01)


@pytest.fixture
def sample_w_field() -> np.ndarray:
    """Sample 2D plate deflection field."""
    x = np.linspace(0, 1, 10)
    y = np.linspace(0, 1, 10)
    X, Y = np.meshgrid(x, y)
    return np.sin(np.pi * X) * np.sin(np.pi * Y) * 0.001


# --- Tests: plot_overpressure returns Figure in notebook mode ---


def test_plot_overpressure_returns_figure_notebook(
    viz: InlineVisualizer, sample_time: np.ndarray, sample_pressure: np.ndarray
) -> None:
    """plot_overpressure returns a Figure when is_notebook=True."""
    with patch.object(InlineVisualizer, "is_notebook", return_value=True):
        fig = viz.plot_overpressure(
            t=sample_time, P=sample_pressure, W=5.0, R=10.0, b=1.8
        )

    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert "s" in ax.get_xlabel().lower() or "s" in ax.get_xlabel()
    assert "Pa" in ax.get_ylabel()
    import matplotlib.pyplot as plt
    plt.close(fig)


# --- Tests: plot_waveform_comparison returns Figure in notebook mode ---


def test_plot_waveform_comparison_returns_figure_notebook(
    viz: InlineVisualizer, sample_time: np.ndarray, sample_pressure: np.ndarray
) -> None:
    """plot_waveform_comparison returns a Figure when is_notebook=True."""
    analytical = sample_pressure * 0.95  # Slightly different for comparison
    with patch.object(InlineVisualizer, "is_notebook", return_value=True):
        fig = viz.plot_waveform_comparison(
            t=sample_time, pinn_P=sample_pressure, analytical_P=analytical
        )

    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert "s" in ax.get_xlabel().lower() or "s" in ax.get_xlabel()
    assert "Pa" in ax.get_ylabel()
    # Should have a legend with two entries
    legend = ax.get_legend()
    assert legend is not None
    assert len(legend.get_texts()) == 2
    import matplotlib.pyplot as plt
    plt.close(fig)


# --- Tests: plot_plate_heatmap returns Figure in notebook mode ---


def test_plot_plate_heatmap_returns_figure_notebook(
    viz: InlineVisualizer, sample_w_field: np.ndarray
) -> None:
    """plot_plate_heatmap returns a Figure when is_notebook=True."""
    with patch.object(InlineVisualizer, "is_notebook", return_value=True):
        fig = viz.plot_plate_heatmap(
            w_field=sample_w_field,
            x_range=(0.0, 1.0),
            y_range=(0.0, 1.0),
            time_step=0.001,
        )

    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert "m" in ax.get_xlabel()
    assert "m" in ax.get_ylabel()
    # Colorbar adds an extra axes
    assert len(fig.axes) > 1
    import matplotlib.pyplot as plt
    plt.close(fig)


# --- Tests: PNG file creation in non-notebook mode ---


def test_plot_overpressure_saves_png(
    viz: InlineVisualizer,
    sample_time: np.ndarray,
    sample_pressure: np.ndarray,
    tmp_path,
) -> None:
    """plot_overpressure saves a valid PNG file when is_notebook=False."""
    save_path = str(tmp_path / "overpressure.png")
    with patch.object(InlineVisualizer, "is_notebook", return_value=False):
        result = viz.plot_overpressure(
            t=sample_time, P=sample_pressure, W=5.0, R=10.0, b=1.8, save_path=save_path
        )

    assert result is None
    with open(save_path, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n"


def test_plot_waveform_comparison_saves_png(
    viz: InlineVisualizer,
    sample_time: np.ndarray,
    sample_pressure: np.ndarray,
    tmp_path,
) -> None:
    """plot_waveform_comparison saves a valid PNG file when is_notebook=False."""
    save_path = str(tmp_path / "waveform.png")
    analytical = sample_pressure * 0.95
    with patch.object(InlineVisualizer, "is_notebook", return_value=False):
        result = viz.plot_waveform_comparison(
            t=sample_time,
            pinn_P=sample_pressure,
            analytical_P=analytical,
            save_path=save_path,
        )

    assert result is None
    with open(save_path, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n"


def test_plot_plate_heatmap_saves_png(
    viz: InlineVisualizer, sample_w_field: np.ndarray, tmp_path
) -> None:
    """plot_plate_heatmap saves a valid PNG file when is_notebook=False."""
    save_path = str(tmp_path / "heatmap.png")
    with patch.object(InlineVisualizer, "is_notebook", return_value=False):
        result = viz.plot_plate_heatmap(
            w_field=sample_w_field,
            x_range=(0.0, 1.0),
            y_range=(0.0, 1.0),
            time_step=0.001,
            save_path=save_path,
        )

    assert result is None
    with open(save_path, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n"


# --- Tests: ValueError raised for empty arrays ---


def test_plot_overpressure_raises_for_empty_t(viz: InlineVisualizer) -> None:
    """plot_overpressure raises ValueError when t array is empty."""
    with pytest.raises(ValueError, match="'t' array is empty"):
        viz.plot_overpressure(
            t=np.array([]),
            P=np.array([1.0, 2.0]),
            W=5.0,
            R=10.0,
            b=1.8,
        )


def test_plot_waveform_comparison_raises_for_empty_arrays(
    viz: InlineVisualizer,
) -> None:
    """plot_waveform_comparison raises ValueError for empty input arrays."""
    t = np.array([])
    pinn_P = np.array([1.0, 2.0])
    analytical_P = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="'t' array is empty"):
        viz.plot_waveform_comparison(t=t, pinn_P=pinn_P, analytical_P=analytical_P)


def test_plot_plate_heatmap_raises_for_empty_w_field(viz: InlineVisualizer) -> None:
    """plot_plate_heatmap raises ValueError when w_field is empty."""
    with pytest.raises(ValueError, match="'w_field' array is empty"):
        viz.plot_plate_heatmap(
            w_field=np.array([]).reshape(0, 0),
            x_range=(0.0, 1.0),
            y_range=(0.0, 1.0),
            time_step=0.001,
        )
