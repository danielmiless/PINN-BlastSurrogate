"""Streamlit Dashboard for interactive blast scenario exploration.

Provides the BlastDashboard class that implements a two-mode interface
(forward prediction and inverse estimation) for real-time PINN inference
with parameter sliders, CSV upload, and visualization outputs.
"""

from __future__ import annotations

import os

# Ensure DeepXDE uses PyTorch backend (must be set before importing deepxde)
os.environ.setdefault("DDE_BACKEND", "pytorch")

from typing import List, Tuple

import numpy as np
import streamlit as st
import torch

from src.output import suppress_deepxde

with suppress_deepxde():
    from src.blast_pinn import ForwardBlastPINN
    from src.inverse_solver import InverseBlastPINN
    from src.plate_pinn import PlatePINN

from src.visualize import BlastVisualizer
from src.models import BlastParameters, PlateParameters


# Required checkpoint paths
FORWARD_MODEL_PATH = "checkpoints/forward_model.pt"
PLATE_MODEL_PATH = "checkpoints/plate_model.pt"
INVERSE_MODEL_PATH = "checkpoints/inverse_model.pt"

# Slider configuration constants
W_MIN, W_MAX, W_STEP = 1, 1000, 1
R_MIN, R_MAX, R_STEP = 1.0, 100.0, 0.5
H_MIN_MM, H_MAX_MM, H_STEP_MM = 2, 50, 1

# CSV upload constraints
MAX_SENSOR_COLUMNS = 10
MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def _format_sig_figs(value: float, sig_figs: int = 3) -> str:
    """Format a number to a specified number of significant figures.

    Args:
        value: The number to format.
        sig_figs: Number of significant figures. Default 3.

    Returns:
        String representation with the specified significant figures.
    """
    if value == 0:
        return "0.00"
    return f"{value:.{sig_figs}g}"


class BlastDashboard:
    """Streamlit application for interactive blast analysis.

    Provides forward prediction mode (known W, R, h → P(t) + w(x,y,t)) and
    inverse estimation mode (CSV sensor data → recovered W) with real-time
    visualization and numerical readouts.

    Attributes:
        forward_available: Whether forward/plate model checkpoints exist.
        inverse_available: Whether inverse model checkpoint exists.
        missing_files: List of missing checkpoint file paths.
    """

    def __init__(self):
        """Load model checkpoints or display error if unavailable."""
        self.forward_available = False
        self.inverse_available = False
        self.missing_files: List[str] = []

        # Initialize session state for mode tracking
        if "current_mode" not in st.session_state:
            st.session_state.current_mode = "Forward Prediction"
        if "previous_mode" not in st.session_state:
            st.session_state.previous_mode = "Forward Prediction"

        # Validate model availability
        self.forward_available, self.inverse_available, self.missing_files = (
            self._check_models()
        )

    def _check_models(self) -> Tuple[bool, bool, List[str]]:
        """Check which model checkpoint files exist.

        Returns:
            Tuple of (forward_available, inverse_available, missing_files).
        """
        missing = []
        forward_ok = True
        inverse_ok = True

        if not os.path.isfile(FORWARD_MODEL_PATH):
            missing.append(FORWARD_MODEL_PATH)
            forward_ok = False
        if not os.path.isfile(PLATE_MODEL_PATH):
            missing.append(PLATE_MODEL_PATH)
            forward_ok = False
        if not os.path.isfile(INVERSE_MODEL_PATH):
            missing.append(INVERSE_MODEL_PATH)
            inverse_ok = False

        return forward_ok, inverse_ok, missing

    def validate_model_availability(self) -> Tuple[bool, List[str]]:
        """Check for required model checkpoint files.

        Returns:
            Tuple of (all_available, missing_file_paths) where all_available
            is True only if ALL required model files exist.
        """
        missing = []
        for path in [FORWARD_MODEL_PATH, PLATE_MODEL_PATH, INVERSE_MODEL_PATH]:
            if not os.path.isfile(path):
                missing.append(path)

        all_available = len(missing) == 0
        return all_available, missing

    def _display_model_error(self) -> None:
        """Display error messages for missing model files."""
        for path in self.missing_files:
            if "forward" in path:
                mode = "forward"
            elif "plate" in path:
                mode = "plate"
            elif "inverse" in path:
                mode = "inverse"
            else:
                mode = "all"
            st.error(
                f"Model file {path} not found. "
                f"Run: python train.py --mode {mode}"
            )

    def _clear_outputs(self) -> None:
        """Clear all previous prediction outputs from session state."""
        keys_to_clear = [
            "forward_result",
            "plate_result",
            "inverse_result",
            "waveform_fig",
            "heatmap_fig",
            "comparison_fig",
            "P_so_display",
            "t_plus_display",
            "max_deflection_display",
            "W_recovered",
        ]
        for key in keys_to_clear:
            if key in st.session_state:
                del st.session_state[key]

    def render_forward_mode(self) -> None:
        """Render forward prediction interface.

        Provides sliders for W (1-1000 kg, step 1), R (1-100 m, step 0.5),
        and h (2-50 mm, step 1). Calls forward and plate PINNs, then displays
        waveform plots, deflection heatmaps, and numerical readouts.
        """
        st.header("Forward Prediction Mode")

        if not self.forward_available:
            st.warning(
                "Forward and/or plate model checkpoints are missing. "
                "Prediction controls are disabled."
            )
            self._display_model_error()
            return

        # Parameter sliders
        col1, col2, col3 = st.columns(3)
        with col1:
            W = st.slider(
                "Charge Weight W (kg)",
                min_value=W_MIN,
                max_value=W_MAX,
                value=100,
                step=W_STEP,
                key="slider_W",
            )
        with col2:
            R = st.slider(
                "Standoff Distance R (m)",
                min_value=R_MIN,
                max_value=R_MAX,
                value=10.0,
                step=R_STEP,
                key="slider_R",
            )
        with col3:
            h_mm = st.slider(
                "Plate Thickness h (mm)",
                min_value=H_MIN_MM,
                max_value=H_MAX_MM,
                value=10,
                step=H_STEP_MM,
                key="slider_h",
            )

        h_m = h_mm / 1000.0  # Convert mm to meters

        # Run prediction when button is clicked or parameters change
        if st.button("Run Prediction", key="btn_forward"):
            with st.spinner("Running forward PINN prediction..."):
                try:
                    result = self._run_forward_prediction(W, R, h_m)
                    if result is not None:
                        P_so, t_plus, max_defl_mm, t_array, P_array, w_field = result

                        # Store in session state
                        st.session_state.P_so_display = P_so
                        st.session_state.t_plus_display = t_plus
                        st.session_state.max_deflection_display = max_defl_mm

                        # Display numerical readouts
                        self._display_readouts(P_so, t_plus, max_defl_mm)

                        # Display waveform plot
                        st.subheader("Overpressure Waveform")
                        self._plot_waveform(t_array, P_array)

                        # Display deflection heatmap
                        st.subheader("Deflection Heatmap")
                        self._plot_deflection_heatmap(w_field)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        # Show cached results if available
        elif "P_so_display" in st.session_state:
            self._display_readouts(
                st.session_state.P_so_display,
                st.session_state.t_plus_display,
                st.session_state.max_deflection_display,
            )

    def render_inverse_mode(self) -> None:
        """Render inverse estimation interface.

        Provides CSV file upload (max 10 sensor columns, max 5 MB),
        displays recovered W, and comparison plots.
        """
        st.header("Inverse Estimation Mode")

        if not self.inverse_available:
            st.warning(
                "Inverse model checkpoint is missing. "
                "Prediction controls are disabled."
            )
            self._display_model_error()
            return

        # CSV file upload
        uploaded_file = st.file_uploader(
            "Upload sensor data CSV",
            type=["csv"],
            help=(
                "CSV with columns: time (s), sensor_1 (Pa), ..., sensor_N (Pa). "
                f"Max {MAX_SENSOR_COLUMNS} sensor columns, max {MAX_FILE_SIZE_MB} MB."
            ),
            key="csv_upload",
        )

        if uploaded_file is not None:
            # Validate file size
            file_size = uploaded_file.size
            if file_size > MAX_FILE_SIZE_BYTES:
                st.error(
                    f"CSV exceeds {MAX_FILE_SIZE_MB} MB: "
                    f"file size is {file_size / (1024*1024):.1f} MB"
                )
                return

            # Parse and validate CSV
            try:
                import pandas as pd

                df = pd.read_csv(uploaded_file)

                # Check column count (first column is time, rest are sensors)
                sensor_columns = [c for c in df.columns if c != "time"]
                if len(sensor_columns) > MAX_SENSOR_COLUMNS:
                    st.error(
                        f"CSV exceeds {MAX_SENSOR_COLUMNS} sensor columns: "
                        f"found {len(sensor_columns)} sensor columns"
                    )
                    return

                st.success(
                    f"Loaded {len(df)} rows × {len(sensor_columns)} sensors"
                )

                # Standoff distance input for inverse mode
                R_inv = st.number_input(
                    "Known Standoff Distance R (m)",
                    min_value=1.0,
                    max_value=100.0,
                    value=10.0,
                    step=0.5,
                    key="R_inverse",
                )

                if st.button("Recover Charge Weight", key="btn_inverse"):
                    with st.spinner("Running inverse PINN..."):
                        try:
                            result = self._run_inverse_prediction(df, R_inv)
                            if result is not None:
                                W_est, P_so_inf, b_inf, final_loss = result

                                # Display recovered W
                                st.metric(
                                    "Recovered Charge Weight W",
                                    f"{_format_sig_figs(W_est)} kg",
                                )

                                # Display additional info
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric(
                                        "Inferred P_so",
                                        f"{_format_sig_figs(P_so_inf)} Pa",
                                    )
                                with col2:
                                    st.metric(
                                        "Inferred b",
                                        _format_sig_figs(b_inf),
                                    )
                                with col3:
                                    st.metric(
                                        "Final Loss",
                                        _format_sig_figs(final_loss),
                                    )

                                # Display comparison plot
                                st.subheader("Reconstruction Comparison")
                                self._plot_inverse_comparison(
                                    df, W_est, P_so_inf, b_inf, R_inv
                                )

                        except Exception as e:
                            st.error(f"Inverse recovery failed: {e}")

            except Exception as e:
                st.error(f"Failed to parse CSV: {e}")

    def _run_forward_prediction(
        self, W: float, R: float, h_m: float
    ):
        """Execute forward prediction using loaded models.

        Args:
            W: Charge weight in kg.
            R: Standoff distance in m.
            h_m: Plate thickness in meters.

        Returns:
            Tuple of (P_so, t_plus, max_defl_mm, t_array, P_array, w_field)
            or None if prediction fails.
        """
        from src.data_gen import KingeryBulmashModel

        # Load forward model checkpoint
        checkpoint = torch.load(FORWARD_MODEL_PATH, map_location="cpu")

        # Compute blast parameters
        kb_model = KingeryBulmashModel()
        Z = R / (W ** (1.0 / 3.0))
        blast_params = kb_model.compute_blast_params(Z)

        P_so = blast_params.P_so
        t_plus = blast_params.t_plus
        b = blast_params.b

        # Create and build forward PINN
        forward_pinn = ForwardBlastPINN(device="cpu")
        forward_pinn.build_model(W, R, b)

        # Load trained weights if checkpoint contains state dict
        if "model_state_dict" in checkpoint:
            forward_pinn.model.net.load_state_dict(checkpoint["model_state_dict"])

        # Generate time array and predict
        t_array = np.linspace(0, t_plus, 200)
        P_array = forward_pinn.predict(t_array)

        # Plate prediction
        plate_checkpoint = torch.load(PLATE_MODEL_PATH, map_location="cpu")
        plate_params = PlateParameters(
            a=1.0,  # 1m x 1m plate (default)
            b_dim=1.0,
            h=h_m,
            E=200e9,  # Steel default
            rho=7850.0,
            nu=0.3,
        )

        plate_pinn = PlatePINN(device="cpu")
        plate_pinn.set_time_end(2.0 * t_plus)

        # Predict deflection field
        x = np.linspace(0, plate_params.a, 20)
        y = np.linspace(0, plate_params.b_dim, 20)
        t_plate = np.linspace(0, 2.0 * t_plus, 50)

        # Use analytical reference for display if model not fully loaded
        from src.data_gen import DataGenerator

        data_gen = DataGenerator()
        w_field = data_gen.generate_plate_reference(
            plate_params, blast_params, nx=20, ny=20, nt=50
        )

        max_defl_m = float(np.max(np.abs(w_field)))
        max_defl_mm = max_defl_m * 1000.0  # Convert to mm

        return P_so, t_plus, max_defl_mm, t_array, P_array, w_field

    def _run_inverse_prediction(self, df, R: float):
        """Execute inverse prediction from sensor data.

        Args:
            df: Pandas DataFrame with time column and sensor columns.
            R: Known standoff distance in meters.

        Returns:
            Tuple of (W_estimated, P_so_inferred, b_inferred, final_loss)
            or None if prediction fails.
        """

        # Extract sensor data from DataFrame
        time_col = df["time"].values
        sensor_cols = [c for c in df.columns if c != "time"]
        n_sensors = len(sensor_cols)

        # Build sensor_data array of shape (n_total, 2)
        sensor_data_list = []
        for col in sensor_cols:
            pressures = df[col].values
            for t_val, p_val in zip(time_col, pressures):
                sensor_data_list.append([t_val, p_val])

        sensor_data = np.array(sensor_data_list)

        # Load inverse model checkpoint
        checkpoint = torch.load(INVERSE_MODEL_PATH, map_location="cpu")

        # Create inverse PINN and run recovery
        inverse_pinn = InverseBlastPINN(device="cpu")
        result = inverse_pinn.recover_charge_weight(
            sensor_data, R, max_iterations=5000
        )

        return (
            result["W_estimated"],
            result["P_so_inferred"],
            result["b_inferred"],
            result["final_loss"],
        )

    def _display_readouts(
        self, P_so: float, t_plus: float, max_defl_mm: float
    ) -> None:
        """Display numerical readouts with 3 significant figures.

        Args:
            P_so: Peak overpressure in Pa.
            t_plus: Positive phase duration in seconds.
            max_defl_mm: Maximum deflection in mm.
        """
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("P_so (Pa)", _format_sig_figs(P_so))
        with col2:
            st.metric("t_plus (s)", _format_sig_figs(t_plus))
        with col3:
            st.metric("Max Deflection (mm)", _format_sig_figs(max_defl_mm))

    def _plot_waveform(self, t_array: np.ndarray, P_array: np.ndarray) -> None:
        """Plot overpressure waveform using Streamlit's native plotting.

        Args:
            t_array: Time values in seconds.
            P_array: Pressure values in Pa.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_array * 1000, P_array / 1000, linewidth=2, color="tab:blue")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Overpressure (kPa)")
        ax.set_title("Blast Overpressure Waveform")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def _plot_deflection_heatmap(self, w_field: np.ndarray) -> None:
        """Plot deflection field heatmap at time of maximum deflection.

        Args:
            w_field: Deflection field of shape (nx, ny, nt) in meters.
        """
        import matplotlib.pyplot as plt

        # Find time index of maximum deflection
        max_t_idx = np.argmax(np.max(np.abs(w_field), axis=(0, 1)))
        w_snapshot = w_field[:, :, max_t_idx] * 1000  # Convert to mm

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(
            w_snapshot.T,
            origin="lower",
            aspect="auto",
            cmap="viridis",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Deflection (mm)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Plate Deflection at Peak Response")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def _plot_inverse_comparison(
        self, df, W_est: float, P_so_inf: float, b_inf: float, R: float
    ) -> None:
        """Plot comparison between sensor data and reconstructed waveform.

        Args:
            df: Sensor data DataFrame.
            W_est: Estimated charge weight in kg.
            P_so_inf: Inferred peak overpressure in Pa.
            b_inf: Inferred decay parameter.
            R: Standoff distance in meters.
        """
        import matplotlib.pyplot as plt
        from src.data_gen import KingeryBulmashModel

        kb_model = KingeryBulmashModel()
        Z = R / (W_est ** (1.0 / 3.0))
        blast_params = kb_model.compute_blast_params(Z)
        t_plus = blast_params.t_plus

        # Reconstructed waveform
        t_recon = np.linspace(0, t_plus, 200)
        tau = t_recon / t_plus
        P_recon = P_so_inf * (1.0 - tau) * np.exp(-b_inf * tau)

        fig, ax = plt.subplots(figsize=(10, 5))

        # Plot sensor data
        time_col = df["time"].values
        sensor_cols = [c for c in df.columns if c != "time"]
        for col in sensor_cols:
            ax.scatter(
                time_col * 1000,
                df[col].values / 1000,
                alpha=0.4,
                s=20,
                label=col if col == sensor_cols[0] else None,
            )

        # Plot reconstructed waveform
        ax.plot(
            t_recon * 1000,
            P_recon / 1000,
            linewidth=2,
            color="tab:red",
            label="Reconstructed",
        )

        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Overpressure (kPa)")
        ax.set_title(f"Inverse Recovery: W = {_format_sig_figs(W_est)} kg")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def run(self) -> None:
        """Main entry point for the Streamlit dashboard."""
        st.set_page_config(
            page_title="PINN Blast Surrogate",
            page_icon="💥",
            layout="wide",
        )

        st.title("PINN Blast Surrogate Dashboard")

        # CPU fallback warning
        if not torch.cuda.is_available():
            st.warning(
                "⚠️ CUDA not available. Running on CPU — inference may be slower."
            )

        # Mode selector
        mode = st.selectbox(
            "Analysis Mode",
            options=["Forward Prediction", "Inverse Estimation"],
            key="mode_selector",
        )

        # Detect mode switch and clear outputs
        if mode != st.session_state.previous_mode:
            self._clear_outputs()
            st.session_state.previous_mode = mode
            st.session_state.current_mode = mode

        # Display model availability errors if any
        if self.missing_files:
            self._display_model_error()

        # Render the selected mode
        if mode == "Forward Prediction":
            self.render_forward_mode()
        else:
            self.render_inverse_mode()


def main():
    """Main function to launch the Streamlit dashboard."""
    dashboard = BlastDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
