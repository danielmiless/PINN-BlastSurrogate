"""Inline visualization for notebook environments.

Provides notebook-friendly static plots of blast overpressure predictions
and plate displacement results. Detects environment (Jupyter/IPython vs script)
and renders accordingly: inline for notebooks, file save for scripts.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


class InlineVisualizer:
    """Notebook-friendly visualization for PINN outputs.

    Detects environment (Jupyter/IPython vs script) and renders
    accordingly: inline for notebooks, file save for scripts.
    """

    @staticmethod
    def is_notebook() -> bool:
        """Detect if running in a Jupyter/IPython notebook kernel.

        Uses get_ipython().__class__.__name__ to check for notebook
        kernels. Returns False for standard Python interpreters and
        IPython terminal sessions.

        Returns:
            True if running inside a Jupyter notebook, False otherwise.
        """
        try:
            shell = get_ipython().__class__.__name__  # type: ignore[name-defined]
            if shell == "ZMQInteractiveShell":
                return True  # Jupyter notebook or qtconsole
            elif shell == "TerminalInteractiveShell":
                return False  # Terminal IPython
            else:
                return False
        except Exception:
            return False

    @staticmethod
    def _validate_array(arr: np.ndarray, name: str) -> None:
        """Validate that an array is non-empty and finite.

        Args:
            arr: Array to validate.
            name: Parameter name for error messages.

        Raises:
            ValueError: If array is empty or has zero size.
        """
        if arr.size == 0:
            raise ValueError(
                f"'{name}' array is empty. Provide a non-empty array for plotting."
            )

    def plot_overpressure(
        self,
        t: np.ndarray,
        P: np.ndarray,
        W: float,
        R: float,
        b: float,
        save_path: Optional[str] = None,
    ) -> Optional[Figure]:
        """2D overpressure-vs-time line plot with physical units.

        Args:
            t: Time array in seconds.
            P: Overpressure array in Pascals.
            W: Charge weight (kg) for title annotation.
            R: Standoff distance (m) for title annotation.
            b: Decay parameter for title annotation.
            save_path: If non-None and not in notebook, save PNG here.

        Returns:
            Figure if in notebook (for inline display), None if saved to file.

        Raises:
            ValueError: If t or P arrays are empty.
        """
        self._validate_array(t, "t")
        self._validate_array(P, "P")

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, P, linewidth=2, color="tab:blue")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Overpressure (Pa)")
        ax.set_title(f"Blast Overpressure — W={W:.2f} kg, R={R:.2f} m, b={b:.2f}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        return self._output(fig, save_path)

    def plot_waveform_comparison(
        self,
        t: np.ndarray,
        pinn_P: np.ndarray,
        analytical_P: np.ndarray,
        title: str = "PINN vs Friedlander",
        save_path: Optional[str] = None,
    ) -> Optional[Figure]:
        """Overlay PINN prediction vs analytical Friedlander waveform.

        Args:
            t: Time array in seconds.
            pinn_P: PINN-predicted overpressure in Pascals.
            analytical_P: Analytical Friedlander overpressure in Pascals.
            title: Plot title.
            save_path: If non-None and not in notebook, save PNG here.

        Returns:
            Figure if in notebook (for inline display), None if saved to file.

        Raises:
            ValueError: If any input array is empty.
        """
        self._validate_array(t, "t")
        self._validate_array(pinn_P, "pinn_P")
        self._validate_array(analytical_P, "analytical_P")

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, pinn_P, label="PINN Prediction", linewidth=2, color="tab:blue")
        ax.plot(
            t,
            analytical_P,
            label="Analytical (Friedlander)",
            linewidth=2,
            linestyle="--",
            color="tab:orange",
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Overpressure (Pa)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        return self._output(fig, save_path)

    def plot_plate_heatmap(
        self,
        w_field: np.ndarray,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        time_step: float,
        save_path: Optional[str] = None,
    ) -> Optional[Figure]:
        """Heatmap of plate deflection at a specific time step.

        Args:
            w_field: 2D deflection array (nx, ny) in meters.
            x_range: (x_min, x_max) in meters.
            y_range: (y_min, y_max) in meters.
            time_step: Time value in seconds (for title).
            save_path: If non-None and not in notebook, save PNG here.

        Returns:
            Figure if in notebook (for inline display), None if saved to file.

        Raises:
            ValueError: If w_field is empty.
        """
        self._validate_array(w_field, "w_field")

        fig, ax = plt.subplots(figsize=(10, 7.5))
        im = ax.imshow(
            w_field.T,
            origin="lower",
            aspect="auto",
            extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
            cmap="viridis",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Deflection (m)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Plate Deflection at t = {time_step:.4f} s")
        fig.tight_layout()

        return self._output(fig, save_path)

    def _output(self, fig: Figure, save_path: Optional[str]) -> Optional[Figure]:
        """Handle dual-mode output: inline display or PNG save.

        In notebook environments, saves to save_path (if provided) and returns
        the Figure for inline rendering.
        In non-notebook environments, saves to save_path as PNG and closes the figure.

        Args:
            fig: The matplotlib Figure to output.
            save_path: File path for PNG save.

        Returns:
            Figure if in notebook, None if saved to file.
        """
        if save_path is not None:
            fig.savefig(save_path, format="png", dpi=150, bbox_inches="tight")

        if self.is_notebook():
            return fig

        # Non-notebook mode: close figure after saving
        plt.close(fig)
        return None
