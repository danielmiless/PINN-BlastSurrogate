"""Property-based tests for the inline visualizer module (src/notebook_viz.py).

Feature: repo-polish-and-colab, Property 5: Plate heatmap has spatial axes and colorbar
Feature: repo-polish-and-colab, Property 6: Non-notebook mode saves valid PNG file
"""

import os
import tempfile
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.notebook_viz import InlineVisualizer


# Strategy for 2D deflection arrays with shape (nx, ny) where nx >= 2, ny >= 2
deflection_arrays = arrays(
    dtype=np.float64,
    shape=st.tuples(
        st.integers(min_value=2, max_value=20),
        st.integers(min_value=2, max_value=20),
    ),
    elements=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)

# Strategy for range tuples (min, max) where min < max
range_tuples = st.tuples(
    st.floats(min_value=-10.0, max_value=9.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
).filter(lambda t: t[0] < t[1])

# Strategy for positive time steps
time_steps = st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False)


# Feature: repo-polish-and-colab, Property 5: Plate heatmap has spatial axes and colorbar
@pytest.mark.property
@settings(max_examples=25)
@given(
    w_field=deflection_arrays,
    x_range=range_tuples,
    y_range=range_tuples,
    time_step=time_steps,
)
def test_plate_heatmap_has_spatial_axes_and_colorbar(
    w_field: np.ndarray,
    x_range: tuple,
    y_range: tuple,
    time_step: float,
) -> None:
    """Property 5: Plate heatmap has spatial axes and colorbar.

    For any valid 2D deflection array w_field (shape (nx, ny) where nx >= 2,
    ny >= 2), x_range and y_range as (min, max) tuples with min < max, and
    time_step > 0, plot_plate_heatmap() SHALL return a Figure containing axis
    labels with a length unit ('m') and at least one colorbar.

    **Validates: Requirements 5.3**
    """
    viz = InlineVisualizer()

    with patch.object(InlineVisualizer, "is_notebook", return_value=True):
        fig = viz.plot_plate_heatmap(
            w_field=w_field,
            x_range=x_range,
            y_range=y_range,
            time_step=time_step,
        )

    assert fig is not None, "plot_plate_heatmap should return a Figure in notebook mode"

    # Get the main axes (first one is the plot axes)
    ax = fig.axes[0]

    # Verify axis labels contain length unit "m"
    xlabel = ax.get_xlabel()
    ylabel = ax.get_ylabel()
    assert "m" in xlabel, f"x-axis label should contain 'm', got: '{xlabel}'"
    assert "m" in ylabel, f"y-axis label should contain 'm', got: '{ylabel}'"

    # Verify colorbar exists: colorbar creates an additional axes in the figure
    assert len(fig.axes) > 1, (
        f"Figure should have more than 1 Axes (colorbar creates additional axes), "
        f"got {len(fig.axes)}"
    )

    # Clean up to avoid memory leaks across hypothesis iterations
    import matplotlib.pyplot as plt
    plt.close(fig)


# --- Strategies for Property 6 ---

# Strategy for 1D time arrays (monotonically increasing, positive, length >= 2)
time_arrays = st.integers(min_value=2, max_value=50).flatmap(
    lambda n: arrays(
        dtype=np.float64,
        shape=n,
        elements=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    ).map(lambda arr: np.sort(arr) + np.arange(len(arr)) * 1e-6)
)

# Strategy for pressure arrays matching time array length
pressure_arrays = st.integers(min_value=2, max_value=50).flatmap(
    lambda n: arrays(
        dtype=np.float64,
        shape=n,
        elements=st.floats(min_value=0.1, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
)

# Strategy for plot method selection: 0 = overpressure, 1 = waveform_comparison, 2 = plate_heatmap
plot_method_choice = st.integers(min_value=0, max_value=2)

# Strategy for positive floats for W, R, b parameters
positive_floats = st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False)


# PNG file signature (first 8 bytes)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# Feature: repo-polish-and-colab, Property 6: Non-notebook mode saves valid PNG file
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    array_len=st.integers(min_value=2, max_value=30),
    W=positive_floats,
    R=positive_floats,
    b=positive_floats,
    method_idx=plot_method_choice,
    heatmap_nx=st.integers(min_value=2, max_value=10),
    heatmap_ny=st.integers(min_value=2, max_value=10),
)
def test_non_notebook_mode_saves_valid_png(
    array_len: int,
    W: float,
    R: float,
    b: float,
    method_idx: int,
    heatmap_nx: int,
    heatmap_ny: int,
) -> None:
    """Property 6: Non-notebook mode saves valid PNG file.

    For any valid plot inputs and a specified save_path string, when
    is_notebook() returns False, calling any plot method with that save_path
    SHALL create a file at that path whose first 8 bytes match the PNG file
    signature (\\x89PNG\\r\\n\\x1a\\n).

    **Validates: Requirements 5.5**
    """
    viz = InlineVisualizer()

    # Create a temporary file for the PNG output
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        save_path = tmp.name

    try:
        # Remove the file so we can verify the plot method creates it
        os.unlink(save_path)

        with patch.object(InlineVisualizer, "is_notebook", return_value=False):
            if method_idx == 0:
                # plot_overpressure
                t = np.sort(np.random.uniform(1e-6, 1.0, size=array_len)) + np.arange(array_len) * 1e-6
                P = np.random.uniform(0.1, 1e6, size=array_len)
                result = viz.plot_overpressure(t=t, P=P, W=W, R=R, b=b, save_path=save_path)
            elif method_idx == 1:
                # plot_waveform_comparison
                t = np.sort(np.random.uniform(1e-6, 1.0, size=array_len)) + np.arange(array_len) * 1e-6
                pinn_P = np.random.uniform(0.1, 1e6, size=array_len)
                analytical_P = np.random.uniform(0.1, 1e6, size=array_len)
                result = viz.plot_waveform_comparison(
                    t=t, pinn_P=pinn_P, analytical_P=analytical_P, save_path=save_path
                )
            else:
                # plot_plate_heatmap
                w_field = np.random.uniform(-1.0, 1.0, size=(heatmap_nx, heatmap_ny))
                result = viz.plot_plate_heatmap(
                    w_field=w_field,
                    x_range=(0.0, 1.0),
                    y_range=(0.0, 1.0),
                    time_step=0.001,
                    save_path=save_path,
                )

        # In non-notebook mode, the method should return None
        assert result is None, "Plot method should return None in non-notebook mode"

        # Verify the file was created
        assert os.path.exists(save_path), f"PNG file should exist at {save_path}"

        # Verify PNG signature (first 8 bytes)
        with open(save_path, "rb") as f:
            header = f.read(8)

        assert header == PNG_SIGNATURE, (
            f"File should start with PNG signature, got: {header!r}"
        )

    finally:
        # Clean up the temporary file
        if os.path.exists(save_path):
            os.unlink(save_path)
