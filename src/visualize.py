"""Visualization engine for blast pressure and plate deflection fields.

Provides animated heatmaps, waveform comparison plots, and interactive HTML
exports for communicating blast effects and validating PINN model behavior.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
import plotly.graph_objects as go


class BlastVisualizer:
    """Visualization engine for pressure and deflection fields.

    Generates animated heatmaps of spatiotemporal fields, overlaid waveform
    comparison plots, and interactive HTML exports with playback controls.
    All outputs include physical units (Pa, m, s) and colorbars with consistent
    scaling across animation frames.
    """

    def animate_pressure_field(
        self,
        P_field: np.ndarray,
        t_array: np.ndarray,
        fps: int = 10,
        output_path: str = "pressure.mp4",
    ) -> str:
        """Generate an animated heatmap of the pressure field P(x, y, t).

        Args:
            P_field: Pressure field array of shape (nx, ny, nt) in Pascals.
            t_array: Time array of shape (nt,) in seconds.
            fps: Frame rate for the animation (minimum 10).
            output_path: File path for the output MP4 video.

        Returns:
            The output file path.
        """
        fps = max(fps, 10)
        nx, ny, nt = P_field.shape

        # Consistent colorbar scaling across all frames
        vmin = float(np.nanmin(P_field))
        vmax = float(np.nanmax(P_field))

        # Minimum 720p resolution
        fig, ax = plt.subplots(figsize=(10, 7.5), dpi=96)
        im = ax.imshow(
            P_field[:, :, 0].T,
            origin="lower",
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
            cmap="hot",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Pressure (Pa)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        title = ax.set_title(f"Pressure Field at t = {t_array[0]:.4f} s")

        def _update(frame: int):
            im.set_data(P_field[:, :, frame].T)
            title.set_text(f"Pressure Field at t = {t_array[frame]:.4f} s")
            return [im, title]

        anim = FuncAnimation(fig, _update, frames=nt, blit=True, interval=1000 / fps)
        anim.save(
            output_path,
            writer="ffmpeg",
            fps=fps,
            codec="h264",
            dpi=96,
            savefig_kwargs={"pad_inches": 0.1},
        )
        plt.close(fig)
        return output_path

    def animate_deflection_field(
        self,
        w_field: np.ndarray,
        t_array: np.ndarray,
        fps: int = 10,
        output_path: str = "deflection.mp4",
    ) -> str:
        """Generate an animated heatmap of the deflection field w(x, y, t).

        Args:
            w_field: Deflection field array of shape (nx, ny, nt) in meters.
            t_array: Time array of shape (nt,) in seconds.
            fps: Frame rate for the animation (minimum 10).
            output_path: File path for the output MP4 video.

        Returns:
            The output file path.
        """
        fps = max(fps, 10)
        nx, ny, nt = w_field.shape

        # Consistent colorbar scaling across all frames
        vmin = float(np.nanmin(w_field))
        vmax = float(np.nanmax(w_field))

        # Minimum 720p resolution
        fig, ax = plt.subplots(figsize=(10, 7.5), dpi=96)
        im = ax.imshow(
            w_field[:, :, 0].T,
            origin="lower",
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Deflection (m)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        title = ax.set_title(f"Deflection Field at t = {t_array[0]:.4f} s")

        def _update(frame: int):
            im.set_data(w_field[:, :, frame].T)
            title.set_text(f"Deflection Field at t = {t_array[frame]:.4f} s")
            return [im, title]

        anim = FuncAnimation(fig, _update, frames=nt, blit=True, interval=1000 / fps)
        anim.save(
            output_path,
            writer="ffmpeg",
            fps=fps,
            codec="h264",
            dpi=96,
            savefig_kwargs={"pad_inches": 0.1},
        )
        plt.close(fig)
        return output_path

    def plot_waveform_comparison(
        self,
        t: np.ndarray,
        pinn_P: np.ndarray,
        analytical_P: np.ndarray,
        title: str = "Overpressure Comparison",
    ) -> Figure:
        """Overlay PINN predictions vs analytical Friedlander solution.

        Both curves are plotted on the same axes with a legend distinguishing
        PINN from analytical. Axes are labeled with physical units.

        Args:
            t: Time array in seconds.
            pinn_P: PINN-predicted overpressure in Pascals.
            analytical_P: Analytical Friedlander overpressure in Pascals.
            title: Plot title.

        Returns:
            Matplotlib Figure with the comparison plot.
        """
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
        return fig

    def export_html(self, fig: go.Figure, output_path: str) -> str:
        """Export a Plotly figure as interactive HTML with playback controls.

        Args:
            fig: A Plotly Figure object (e.g., with animation frames).
            output_path: File path for the output HTML file.

        Returns:
            The output file path.
        """
        # Ensure the figure has animation controls if it contains frames
        if fig.frames:
            # Add play/pause buttons and slider for playback control
            fig.update_layout(
                updatemenus=[
                    dict(
                        type="buttons",
                        showactive=False,
                        y=0,
                        x=0.5,
                        xanchor="center",
                        buttons=[
                            dict(
                                label="▶ Play",
                                method="animate",
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=100, redraw=True),
                                        fromcurrent=True,
                                        mode="immediate",
                                    ),
                                ],
                            ),
                            dict(
                                label="⏸ Pause",
                                method="animate",
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode="immediate",
                                    ),
                                ],
                            ),
                        ],
                    )
                ],
                sliders=[
                    dict(
                        active=0,
                        steps=[
                            dict(
                                args=[
                                    [frame.name],
                                    dict(
                                        frame=dict(duration=100, redraw=True),
                                        mode="immediate",
                                    ),
                                ],
                                label=frame.name if frame.name else str(i),
                                method="animate",
                            )
                            for i, frame in enumerate(fig.frames)
                        ],
                        x=0.1,
                        len=0.8,
                        xanchor="left",
                        y=-0.1,
                        currentvalue=dict(
                            prefix="Frame: ", visible=True, xanchor="center"
                        ),
                        transition=dict(duration=50),
                    )
                ],
            )

        fig.write_html(output_path, include_plotlyjs=True, full_html=True)
        return output_path
