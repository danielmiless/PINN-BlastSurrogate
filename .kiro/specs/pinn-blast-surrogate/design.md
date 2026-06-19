# Design Document: PINN Blast Surrogate

## Overview

PINN-BlastSurrogate is a physics-informed neural network surrogate model that provides real-time blast overpressure prediction and structural plate response analysis. The system comprises three coupled PINN models (forward blast, inverse recovery, plate deflection), a synthetic data generation module, and a Streamlit dashboard for interactive scenario exploration.

The architecture follows a layered pipeline design:
1. **Data layer** — Kingery-Bulmash empirical model provides ground-truth synthetic data for training and validation
2. **Model layer** — Three DeepXDE-based PINNs solve forward, inverse, and coupled structural problems
3. **Training layer** — Multi-objective loss optimization with adaptive weighting (GradNorm) and convergence monitoring
4. **Presentation layer** — Visualization engine and Streamlit dashboard for real-time inference and what-if analysis

The system targets single-GPU execution with sub-100ms inference latency, enabling interactive exploration without full hydrodynamic or finite element simulations.

## Architecture

### High-Level System Architecture

```mermaid
graph TB
    subgraph Data Layer
        DG[data_gen.py<br>Kingery-Bulmash & Navier Series]
    end

    subgraph Model Layer
        FP[blast_pinn.py<br>Forward PINN]
        IP[inverse_solver.py<br>Inverse PINN]
        PP[plate_pinn.py<br>Plate PINN]
    end

    subgraph Training Layer
        TR[trainer.py<br>Loss Orchestration & GradNorm]
    end

    subgraph Presentation Layer
        VZ[visualize.py<br>Matplotlib/Plotly Animations]
        APP[app.py<br>Streamlit Dashboard]
    end

    DG -->|training data| TR
    TR -->|optimizes| FP
    TR -->|optimizes| IP
    TR -->|optimizes| PP
    FP -->|P(x,y,t)| PP
    FP -->|predictions| VZ
    PP -->|w(x,y,t)| VZ
    IP -->|recovered W| VZ
    VZ -->|plots & animations| APP
    FP -->|inference| APP
    IP -->|inference| APP
    PP -->|inference| APP
```

### Data Flow Sequence

```mermaid
sequenceDiagram
    participant User
    participant Dashboard as app.py
    participant Forward as blast_pinn.py
    participant Inverse as inverse_solver.py
    participant Plate as plate_pinn.py
    participant DataGen as data_gen.py
    participant Viz as visualize.py

    Note over User,Viz: Forward Prediction Mode
    User->>Dashboard: Set W, R, h via sliders
    Dashboard->>Forward: predict(W, R, b)
    Forward-->>Dashboard: P(t) waveform
    Dashboard->>Plate: predict(P_field, plate_params)
    Plate-->>Dashboard: w(x, y, t) field
    Dashboard->>Viz: render(P, w)
    Viz-->>Dashboard: plots & heatmaps
    Dashboard-->>User: Display results (<200ms)

    Note over User,Viz: Inverse Estimation Mode
    User->>Dashboard: Upload sensor CSV
    Dashboard->>Inverse: recover(sensor_data, R)
    Inverse-->>Dashboard: W_est, P_so, b, loss
    Dashboard->>Forward: predict(W_est, R, b)
    Forward-->>Dashboard: P(t) reconstructed
    Dashboard->>Viz: render comparison
    Viz-->>Dashboard: overlay plots
    Dashboard-->>User: Display W estimate + plots

    Note over User,Viz: Training Pipeline
    User->>DataGen: generate(W_range, R_range)
    DataGen-->>Forward: collocation + BC/IC data
    DataGen-->>Inverse: noisy sensor samples
    DataGen-->>Plate: reference deflections
```

## Components and Interfaces

### Module: `data_gen.py` — Synthetic Data Generator

**Responsibility:** Produce ground-truth blast parameters, Friedlander waveforms, synthetic sensor observations, and reference plate deflection solutions from analytical models.

```python
@dataclass
class BlastParameters:
    W: float          # Charge weight (kg TNT), range [1, 1000]
    R: float          # Standoff distance (m), range [1, 100]
    Z: float          # Scaled distance (m/kg^(1/3)), computed
    P_so: float       # Peak overpressure (Pa)
    t_plus: float     # Positive phase duration (s)
    b: float          # Decay parameter (dimensionless)
    impulse: float    # Positive phase impulse (Pa·s)

@dataclass
class PlateParameters:
    a: float          # Plate length (m), range [0.3, 3.0]
    b_dim: float      # Plate width (m), range [0.3, 3.0]
    h: float          # Plate thickness (m), range [0.002, 0.05]
    E: float          # Young's modulus (Pa), range [60e9, 220e9]
    rho: float        # Density (kg/m^3), range [2500, 8500]
    nu: float         # Poisson's ratio, range [0.25, 0.35]

class KingeryBulmashModel:
    """Empirical polynomial fits from UFC 3-340-02."""
    
    def compute_blast_params(self, Z: float) -> BlastParameters:
        """Compute P_so, t_plus, impulse from scaled distance Z ∈ [0.05, 40]."""
        ...

    def invert_P_so_to_W(self, P_so: float, R: float, tol: float = 1e-4) -> float:
        """Numerical inversion: given P_so and R, recover W via root-finding."""
        ...

class DataGenerator:
    """Generate training/validation datasets."""
    
    def generate_friedlander_waveform(
        self, params: BlastParameters, n_timesteps: int = 200
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (t_array, P_array) for the analytical Friedlander waveform."""
        ...

    def generate_sensor_data(
        self, params: BlastParameters,
        n_sensors: int = 10,
        n_samples_per_sensor: int = 10,
        snr_db: float = 10.0
    ) -> np.ndarray:
        """Generate noisy sensor observations. Shape: (n_sensors, n_samples, 2) [time, pressure]."""
        ...

    def generate_collocation_points(
        self, domain_bounds: Dict[str, Tuple[float, float]],
        n_points: int = 1000
    ) -> np.ndarray:
        """Latin Hypercube Sampling over spatiotemporal domain."""
        ...

    def generate_plate_reference(
        self, plate_params: PlateParameters,
        blast_params: BlastParameters,
        nx: int = 50, ny: int = 50, nt: int = 100,
        n_series_terms: int = 50
    ) -> np.ndarray:
        """Navier double-series analytical solution for simply-supported plate."""
        ...
```

### Module: `blast_pinn.py` — Forward Blast PINN

**Responsibility:** Solve the Friedlander equation as a forward problem given known blast parameters.

```python
class ForwardBlastPINN:
    """DeepXDE-based PINN for forward overpressure prediction."""
    
    def __init__(
        self,
        layer_sizes: List[int] = [1, 64, 64, 64, 1],
        activation: str = "tanh",
        device: str = "cuda"
    ):
        """Initialize network architecture and DeepXDE model."""
        ...

    def build_model(
        self, W: float, R: float, b: float
    ) -> dde.Model:
        """
        Construct DeepXDE model with:
        - TimeDomain geometry [0, t_plus]
        - PDE residual: dP/dt + (P_so*b/t_plus)*exp(-b*t/t_plus) - ...
        - BC: P(0) = P_so (Dirichlet)
        - Terminal: P(t_plus) = 0
        """
        ...

    def predict(self, t: np.ndarray) -> np.ndarray:
        """Run inference on trained model. Returns P(t) array."""
        ...

    def predict_field(
        self, x: np.ndarray, y: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Predict 2D pressure field P(x,y,t) assuming spherical decay."""
        ...

    def get_hidden_features(self, inputs: np.ndarray) -> np.ndarray:
        """Extract hidden-layer activations for transfer learning to Plate PINN."""
        ...

    def validate_inputs(self, W: float, R: float, b: float) -> None:
        """Raise ValueError if parameters outside valid ranges."""
        ...
```

### Module: `inverse_solver.py` — Inverse Charge Weight Recovery

**Responsibility:** Recover unknown charge weight W from sparse noisy sensor data.

```python
class InverseBlastPINN:
    """DeepXDE-based inverse PINN for charge weight recovery."""
    
    def __init__(
        self,
        layer_sizes: List[int] = [1, 64, 64, 64, 1],
        activation: str = "tanh",
        P_so_init: float = 1e5,
        b_init: float = 1.5,
        device: str = "cuda"
    ):
        """
        Initialize with trainable parameters P_so and b.
        Uses dde.Variable for learnable blast parameters.
        """
        ...

    def build_model(
        self, sensor_data: np.ndarray, R: float
    ) -> dde.Model:
        """
        Construct inverse model:
        - PDE residual same as forward, but P_so, b are trainable
        - Data loss from sensor observations
        - Physics constraints enforce Friedlander structure
        """
        ...

    def recover_charge_weight(
        self, sensor_data: np.ndarray, R: float,
        max_iterations: int = 10000
    ) -> Dict[str, float]:
        """
        Run inverse optimization. Returns:
        {
            'W_estimated': float,
            'P_so_inferred': float,
            'b_inferred': float,
            'final_loss': float,
            'excluded_readings': int
        }
        """
        ...

    def validate_sensor_data(
        self, sensor_data: np.ndarray, R: float
    ) -> Tuple[np.ndarray, int]:
        """
        Filter physically invalid readings.
        Returns (valid_data, n_excluded).
        """
        ...
```

### Module: `plate_pinn.py` — Kirchhoff Plate PINN

**Responsibility:** Solve the Kirchhoff thin-plate equation coupled to blast loading.

```python
class PlatePINN:
    """DeepXDE-based PINN for plate deflection under blast loading."""
    
    def __init__(
        self,
        layer_sizes: List[int] = [3, 128, 128, 128, 128, 1],
        activation: str = "tanh",
        forward_pinn: Optional[ForwardBlastPINN] = None,
        device: str = "cuda"
    ):
        """
        Initialize plate model.
        If forward_pinn provided, use transfer learning (hidden features or weight init).
        Input: (x, y, t) -> output: w(x, y, t)
        """
        ...

    def build_model(
        self, plate_params: PlateParameters,
        pressure_field: Callable[[np.ndarray], np.ndarray]
    ) -> dde.Model:
        """
        Construct model with:
        - Geometry: Rectangle [0,a] x [0,b] x TimeDomain [0, 2*t_plus]
        - PDE: D * nabla4(w) + rho*h*w_tt = P(x,y,t)
        - BCs: w=0 on edges, d2w/dn2=0 on edges (simply-supported)
        - IC: w(x,y,0) = 0, dw/dt(x,y,0) = 0
        """
        ...

    def predict(
        self, x: np.ndarray, y: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Predict deflection field w(x, y, t). Shape: (nx, ny, nt)."""
        ...

    def validate_inputs(
        self, plate_params: PlateParameters,
        pressure_field: np.ndarray
    ) -> None:
        """Validate plate parameters and pressure field physical bounds."""
        ...
```

### Module: `trainer.py` — Training Orchestrator

**Responsibility:** Manage multi-objective loss computation, adaptive weighting, convergence monitoring, and training loop.

```python
@dataclass
class TrainingConfig:
    max_iterations: int = 50000
    learning_rate: float = 1e-3
    lr_min: float = 1e-6
    lambda_pde: float = 1.0
    lambda_bc: float = 10.0
    lambda_ic: float = 10.0
    gradnorm_interval: int = 1000
    convergence_threshold: float = 1e-4
    convergence_window: int = 500
    divergence_multiplier: float = 10.0
    divergence_patience: int = 2000

class PINNTrainer:
    """Multi-objective training with GradNorm and convergence detection."""
    
    def __init__(self, config: TrainingConfig, log_dir: str = "./logs"):
        ...

    def train(self, model: dde.Model) -> Dict[str, Any]:
        """
        Execute training loop with:
        - Adam optimizer + cosine annealing schedule
        - GradNorm rebalancing every gradnorm_interval iterations
        - Convergence detection (PDE residual < threshold over window)
        - Divergence detection (NaN or loss > 10x baseline)
        Returns training history dict.
        """
        ...

    def compute_gradnorm_weights(
        self, model: dde.Model, losses: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Rebalance loss weights by inverse gradient magnitude."""
        ...

    def check_convergence(self, loss_history: List[float]) -> bool:
        """Check if mean PDE residual over last window < threshold."""
        ...

    def check_divergence(
        self, current_loss: float, baseline_loss: float, iteration: int
    ) -> bool:
        """Detect NaN or sustained loss explosion."""
        ...
```

### Module: `visualize.py` — Visualization Engine

**Responsibility:** Generate animated heatmaps, comparison plots, and export to MP4/HTML.

```python
class BlastVisualizer:
    """Visualization engine for pressure and deflection fields."""
    
    def animate_pressure_field(
        self, P_field: np.ndarray, t_array: np.ndarray,
        fps: int = 10, output_path: str = "pressure.mp4"
    ) -> str:
        """Animated heatmap of P(x,y,t). Returns output file path."""
        ...

    def animate_deflection_field(
        self, w_field: np.ndarray, t_array: np.ndarray,
        fps: int = 10, output_path: str = "deflection.mp4"
    ) -> str:
        """Animated heatmap of w(x,y,t). Returns output file path."""
        ...

    def plot_waveform_comparison(
        self, t: np.ndarray,
        pinn_P: np.ndarray, analytical_P: np.ndarray,
        title: str = "Overpressure Comparison"
    ) -> Figure:
        """Overlay PINN vs analytical with legend and units."""
        ...

    def export_html(self, fig: Figure, output_path: str) -> str:
        """Export Plotly figure as interactive HTML with playback controls."""
        ...
```

### Module: `app.py` — Streamlit Dashboard

**Responsibility:** Interactive web interface for parameter exploration and real-time inference.

```python
class BlastDashboard:
    """Streamlit application for interactive blast analysis."""
    
    def __init__(self):
        """Load model checkpoints or display error if unavailable."""
        ...

    def render_forward_mode(self) -> None:
        """
        Render forward prediction interface:
        - Sliders for W, R, h
        - Overpressure waveform plot
        - Deflection heatmap
        - Numerical readouts (P_so, t_plus, max_deflection)
        """
        ...

    def render_inverse_mode(self) -> None:
        """
        Render inverse estimation interface:
        - CSV file upload
        - Recovered W display
        - Comparison plots
        """
        ...

    def validate_model_availability(self) -> Tuple[bool, List[str]]:
        """Check for required model checkpoint files."""
        ...
```

## Data Models

### Training Data Structures

```python
@dataclass
class ForwardTrainingData:
    """Data package for forward PINN training."""
    collocation_points: np.ndarray    # Shape: (N, 1) temporal points
    bc_points: np.ndarray             # Shape: (2, 1) boundary time points [0, t_plus]
    bc_values: np.ndarray             # Shape: (2, 1) boundary pressure values [P_so, 0]
    blast_params: BlastParameters     # Physical parameters for PDE residual

@dataclass
class InverseTrainingData:
    """Data package for inverse PINN training."""
    sensor_observations: np.ndarray   # Shape: (n_sensors * n_samples, 2) [time, pressure]
    standoff_distance: float          # Known R
    excluded_count: int               # Number of physically invalid readings removed

@dataclass
class PlateTrainingData:
    """Data package for plate PINN training."""
    collocation_points: np.ndarray    # Shape: (N, 3) spatiotemporal [x, y, t]
    bc_points: np.ndarray             # Shape: (M, 3) boundary points
    bc_values: np.ndarray             # Shape: (M, 1) zero deflection on edges
    ic_points: np.ndarray             # Shape: (K, 3) initial condition points
    ic_values: np.ndarray             # Shape: (K, 1) zero initial deflection
    pressure_field: Callable          # P(x, y, t) from forward PINN or analytical
    plate_params: PlateParameters     # Material and geometry properties
```

### Model Checkpoint Structure

```python
@dataclass
class ModelCheckpoint:
    """Serialized model state for persistence and dashboard loading."""
    model_state_dict: Dict[str, torch.Tensor]
    optimizer_state_dict: Dict[str, Any]
    training_config: TrainingConfig
    loss_history: Dict[str, List[float]]
    convergence_iteration: Optional[int]
    blast_params: Optional[BlastParameters]     # For forward model
    plate_params: Optional[PlateParameters]     # For plate model
    trainable_params: Optional[Dict[str, float]]  # For inverse model (P_so, b)
    metadata: Dict[str, Any]                    # Timestamps, versions, etc.
```

### Inference Results

```python
@dataclass
class ForwardResult:
    """Output from forward PINN prediction."""
    t: np.ndarray             # Time array
    P: np.ndarray             # Overpressure array P(t)
    P_so: float               # Peak overpressure
    t_plus: float             # Positive phase duration
    inference_time_ms: float  # Wall-clock inference time

@dataclass
class InverseResult:
    """Output from inverse PINN recovery."""
    W_estimated: float        # Recovered charge weight (kg)
    P_so_inferred: float      # Inferred peak overpressure (Pa)
    b_inferred: float         # Inferred decay parameter
    final_loss: float         # Final data-fitting loss
    excluded_readings: int    # Count of invalid sensor readings filtered
    convergence_iteration: int  # Iteration at which convergence was reached

@dataclass
class PlateResult:
    """Output from plate PINN prediction."""
    w_field: np.ndarray       # Deflection field, shape (nx, ny, nt)
    max_deflection: float     # Maximum deflection (m)
    x_grid: np.ndarray        # Spatial x coordinates
    y_grid: np.ndarray        # Spatial y coordinates
    t_array: np.ndarray       # Time array
    inference_time_ms: float  # Wall-clock inference time
```

### Sensor Data Format (CSV Upload)

| Column | Type | Unit | Description |
|--------|------|------|-------------|
| time | float | seconds | Measurement timestamp |
| sensor_1 ... sensor_N | float | Pa | Pressure reading per channel |

Maximum: 10 sensor columns, 5 MB file size.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Forward PINN Boundary Condition Satisfaction

*For any* valid combination of charge weight W ∈ [1, 1000] kg, standoff distance R ∈ [1, 100] m, and decay parameter b ∈ [0.1, 10.0], the Forward PINN output SHALL satisfy P(0) = P_so with relative error < 0.1% AND P(t_plus) = 0 with absolute error < 1% of P_so.

**Validates: Requirements 1.3, 1.4**

### Property 2: Forward PINN Non-Negative Overpressure

*For any* valid blast parameters (W, R, b) and *for any* time point t ∈ [0, t_plus], the Forward PINN prediction P(t) SHALL be non-negative.

**Validates: Requirements 1.8**

### Property 3: Forward PINN Input Validation

*For any* parameter tuple (W, R, b) where at least one value falls outside the valid ranges (W ∉ [1, 1000], R ∉ [1, 100], or b ∉ [0.1, 10.0]), the Forward PINN SHALL raise a ValueError identifying the out-of-range parameter and its valid bounds.

**Validates: Requirements 1.7**

### Property 4: Kingery-Bulmash Inversion Round-Trip

*For any* valid charge weight W ∈ [1, 1000] kg and standoff distance R ∈ [1, 100] m yielding Z ∈ [0.5, 40], computing P_so = KB_model(Z) and then inverting via W_recovered = KB_invert(P_so, R) SHALL produce |W_recovered - W| / W < 1e-4.

**Validates: Requirements 2.3**

### Property 5: Sensor Data Physical Bounds Filtering

*For any* sensor data array containing N_invalid readings that violate physical bounds (negative pressure during positive phase or pressure exceeding KB maximum for Z = 0.5), the Inverse PINN sensor validation SHALL exclude exactly N_invalid readings and return the valid subset with the correct excluded count.

**Validates: Requirements 2.5**

### Property 6: Plate PINN Boundary Condition Satisfaction

*For any* valid plate parameters (a, b, h, E, rho, nu within supported ranges) and *for any* point (x, y, t) on the plate boundary (x = 0, x = a, y = 0, or y = b_dim), the Plate PINN prediction w(x, y, t) SHALL have |w| < 1e-3 meters.

**Validates: Requirements 3.2**

### Property 7: Plate Deflection Monotonicity Under Symmetric Loading

*For any* valid plate parameters with symmetric blast loading, the deflection field w(x, y, t) SHALL be non-negative in the loading direction and monotonically non-increasing along any radial path from the plate center to any edge point, at every time step.

**Validates: Requirements 3.5**

### Property 8: Plate PINN Input Validation

*For any* pressure field P(x, y, t) containing values that violate physical bounds (negative pressure during positive phase or pressure exceeding 10 × P_so), the Plate PINN SHALL reject the input with an error specifying which constraint was violated.

**Validates: Requirements 3.7**

### Property 9: Kingery-Bulmash Model Monotonicity

*For any* two scaled distances Z1 < Z2 where both are in [0.05, 40] m/kg^(1/3), the Kingery-Bulmash model SHALL produce P_so(Z1) > P_so(Z2) (peak overpressure decreases with distance), and all outputs (P_so, t_plus, impulse) SHALL be strictly positive.

**Validates: Requirements 4.1**

### Property 10: Data Generator Scaled Distance Validation

*For any* (W, R) combination where Z = R / W^(1/3) falls outside [0.05, 40] m/kg^(1/3), the Data Generator SHALL reject the request with an error indicating the out-of-range Z value and valid bounds.

**Validates: Requirements 4.6**

### Property 11: Sensor Noise Statistics Consistency

*For any* Friedlander waveform and configured SNR level, the synthetic sensor data generated by the Data Generator SHALL have noise with variance matching the specified SNR within 20% relative tolerance (verified over 100+ samples to account for statistical variation).

**Validates: Requirements 4.3**

### Property 12: Convergence Detection Correctness

*For any* loss history sequence where the mean of the last 500 values is below 1e-4, the PINN Trainer convergence detector SHALL fire. *For any* loss history where the mean of the last 500 values is >= 1e-4, it SHALL NOT fire.

**Validates: Requirements 5.4**

### Property 13: Divergence Detection Correctness

*For any* loss history where the composite loss becomes NaN OR exceeds 10× the value at iteration 1000 for more than 2000 consecutive iterations after iteration 1000, the PINN Trainer divergence detector SHALL halt training. *For any* loss history without these conditions, it SHALL NOT halt.

**Validates: Requirements 5.7**

### Property 14: Friedlander Implementation Accuracy

*For any* valid parameters (P_so > 0, t_plus > 0, b > 0) and *for any* time t ∈ [0, t_plus], the Data Generator's Friedlander waveform implementation SHALL match the analytical formula P_so × (1 - t/t_plus) × exp(-b × t/t_plus) with relative error < 1e-6.

**Validates: Requirements 8.1**

### Property 15: Navier Series Convergence

*For any* valid plate parameters within supported ranges, the Navier double-series analytical solution SHALL converge such that the relative difference between the last two partial sums is < 0.1%.

**Validates: Requirements 4.4**

## Error Handling

### Input Validation Errors

| Module | Condition | Error Type | Message Format |
|--------|-----------|------------|----------------|
| `blast_pinn.py` | W, R, or b out of range | `ValueError` | "Parameter {name} = {value} is out of valid range [{min}, {max}]" |
| `inverse_solver.py` | Invalid sensor data format | `ValueError` | "Sensor data must be array of shape (n_sensors, n_samples, 2)" |
| `inverse_solver.py` | All readings physically invalid | `ValueError` | "All {n} sensor readings were excluded as physically invalid. Cannot proceed." |
| `plate_pinn.py` | Pressure field contains invalid values | `ValueError` | "Pressure field violates constraint: {constraint_description}" |
| `plate_pinn.py` | Plate params out of range | `ValueError` | "Plate parameter {name} = {value} outside supported range [{min}, {max}]" |
| `data_gen.py` | Z outside KB polynomial range | `ValueError` | "Scaled distance Z = {Z:.4f} outside valid range [0.05, 40] m/kg^(1/3)" |
| `app.py` | Model files not found | `FileNotFoundError` | "Model file {path} not found. Run: python trainer.py --mode {mode}" |
| `app.py` | CSV upload exceeds limits | `ValueError` | "CSV exceeds {limit}: {detail}" |

### Training Failure Modes

| Condition | Detection | Action |
|-----------|-----------|--------|
| Loss becomes NaN | Check `torch.isnan(loss)` each iteration | Halt training, log iteration and last valid loss |
| Loss explosion | `loss > 10 * loss_at_iter_1000` for 2000 consecutive iterations | Halt training, log divergence details |
| Gradient explosion | `torch.isnan(grad).any()` | Apply gradient clipping (max_norm=1.0), log warning |
| Memory exhaustion | PyTorch CUDA OOM exception | Reduce batch size by 50%, retry; halt after 3 reductions |

### Graceful Degradation

- If GPU unavailable, fall back to CPU with warning about increased latency
- If model checkpoints corrupted, provide clear message with re-training command
- If Plotly unavailable, fall back to Matplotlib-only visualization (no interactive HTML export)
- Dashboard disables prediction controls when models unavailable rather than crashing

## Testing Strategy

### Test Framework and Tools

- **pytest** — Test runner and fixture management
- **Hypothesis** — Property-based testing library (Python)
- **pytest-benchmark** — Performance benchmarks
- **NumPy testing** — `np.testing.assert_allclose` for numerical comparisons

### Property-Based Tests (Hypothesis)

Each correctness property maps to a Hypothesis property test with minimum 100 examples per run.

| Property | Test File | Strategy |
|----------|-----------|----------|
| P1: Boundary conditions | `tests/test_blast_pinn_props.py` | `st.floats` for W, R, b within valid ranges |
| P2: Non-negative P(t) | `tests/test_blast_pinn_props.py` | Same + random t ∈ [0, t_plus] |
| P3: Input validation | `tests/test_blast_pinn_props.py` | `st.floats` outside valid ranges |
| P4: KB round-trip | `tests/test_data_gen_props.py` | `st.floats` for W ∈ [1,1000], R ∈ [1,100] |
| P5: Sensor filtering | `tests/test_inverse_props.py` | `st.arrays` with known invalid entries |
| P6: Plate boundary | `tests/test_plate_pinn_props.py` | Random plate params + boundary points |
| P7: Deflection monotonicity | `tests/test_plate_pinn_props.py` | Random plate params, radial sampling |
| P8: Plate input validation | `tests/test_plate_pinn_props.py` | Pressure fields with violations |
| P9: KB monotonicity | `tests/test_data_gen_props.py` | Pairs of Z values |
| P10: Z range validation | `tests/test_data_gen_props.py` | (W, R) yielding out-of-range Z |
| P11: Noise statistics | `tests/test_data_gen_props.py` | Random waveforms + SNR levels |
| P12: Convergence detection | `tests/test_trainer_props.py` | Random loss history sequences |
| P13: Divergence detection | `tests/test_trainer_props.py` | Loss histories with NaN/explosion |
| P14: Friedlander accuracy | `tests/test_data_gen_props.py` | Random (P_so, t_plus, b, t) tuples |
| P15: Navier convergence | `tests/test_data_gen_props.py` | Random plate params |

**Configuration:**
- Minimum 100 examples per property test (`@settings(max_examples=100)`)
- Each test tagged: `# Feature: pinn-blast-surrogate, Property {N}: {title}`
- Hypothesis profiles: `ci` (100 examples), `dev` (30 examples), `thorough` (500 examples)

### Unit Tests (Example-Based)

| Module | Test Focus | File |
|--------|-----------|------|
| `data_gen.py` | Waveform shape (≥200 steps), LHS point count | `tests/test_data_gen.py` |
| `inverse_solver.py` | Result dict completeness (W, P_so, b, loss keys) | `tests/test_inverse.py` |
| `visualize.py` | Plot generation, axis labels, export formats | `tests/test_visualize.py` |
| `app.py` | Slider configs, mode switching, file upload validation | `tests/test_app.py` |

### Integration Tests

| Scenario | Description | File |
|----------|-------------|------|
| Forward accuracy | NRMSE < 2% vs analytical over 100 param combos | `tests/test_integration.py` |
| KB accuracy | Peak P_so within 10% of KB for Z ∈ [0.5, 40] | `tests/test_integration.py` |
| Inverse recovery | W within 5% for 10 trials with noise | `tests/test_integration.py` |
| Plate accuracy | Max deflection within 5% of Navier for 20 combos | `tests/test_integration.py` |
| Round-trip | Forward→Inverse recovers W within 10% for 90% of 50 cases | `tests/test_integration.py` |
| PDE convergence | Final residual < initial/10 after 5000 iterations | `tests/test_integration.py` |

### Performance Benchmarks

| Benchmark | Pass Criterion | Method |
|-----------|---------------|--------|
| Forward inference | < 50ms median (100 runs, 10 warm-up) | `pytest-benchmark` |
| Plate inference (50×50×100) | < 100ms median | `pytest-benchmark` |
| Dashboard update | < 200ms end-to-end | Manual timing in Streamlit |

### Test Execution

```bash
# Run all property tests
pytest tests/ -m "property" --hypothesis-profile=ci

# Run unit tests only
pytest tests/ -m "not property and not integration and not benchmark"

# Run integration tests (requires trained models)
pytest tests/ -m "integration"

# Run benchmarks
pytest tests/ -m "benchmark" --benchmark-only
```

Tests requiring trained model files are decorated with `@pytest.mark.skipif` that checks for model file availability, printing the required training command when skipped.

