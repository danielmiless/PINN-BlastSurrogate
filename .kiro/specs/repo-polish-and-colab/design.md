# Design Document: Repository Polish & Colab Integration

## Overview

This design addresses three pillars of repository readiness: (1) clean output management for training and dashboard contexts, (2) a ready-to-use Google Colab notebook for GPU-accelerated workflows, and (3) professional repository documentation and hygiene files.

The approach favors minimal invasiveness — output suppression uses context managers that wrap existing code rather than modifying DeepXDE internals, the progress reporter plugs into the existing chunk-based training loop in `PINNTrainer`, and the inline visualizer extends the existing `BlastVisualizer` pattern with a lightweight notebook-aware helper.

## Architecture

```mermaid
graph TD
    subgraph "Output Management Layer"
        A[suppress_deepxde context manager] --> B[stdout/stderr redirect]
        A --> C[DeepXDE logger level override]
        D[ProgressReporter] --> E[tqdm progress bar]
        D --> F[Training summary formatter]
    end

    subgraph "Training Pipeline"
        G[train.py CLI] --> A
        G --> D
        H[PINNTrainer.train] --> D
    end

    subgraph "Dashboard"
        I[src/app.py] --> A
    end

    subgraph "Notebook Environment"
        J[notebooks/colab_quickstart.ipynb] --> K[InlineVisualizer]
        K --> L[matplotlib inline]
        K --> M[plotly notebook renderer]
    end

    subgraph "Repository Files"
        N[README.md]
        O[.gitignore]
        P[LICENSE]
        Q[CONTRIBUTING.md]
    end
```

## Components and Interfaces

### 1. Output Suppression Module (`src/output.py`)

A dedicated module providing context managers and utilities for suppressing DeepXDE's verbose output.

```python
@contextmanager
def suppress_deepxde() -> Generator[None, None, None]:
    """Suppress DeepXDE compilation and training output.
    
    Mechanism:
    1. Redirect sys.stdout and sys.stderr to os.devnull
    2. Set deepxde.config.set_default_float('float32') silently
    3. Set logging level for 'deepxde' logger to CRITICAL
    4. On exit, restore original stdout/stderr and logging levels
    
    Falls back gracefully if suppression fails — emits a warning via
    the Python logging system and continues with default behavior.
    """
```

**Design decisions:**
- Context manager pattern chosen over monkey-patching because it's explicit, composable, and restores state automatically.
- We redirect at the file descriptor level (`os.dup2`) rather than just replacing `sys.stdout`, because DeepXDE's backend (TensorFlow/PyTorch) may write directly to fd 1/2.
- A fallback path ensures training never crashes due to suppression failure.

```python
@contextmanager  
def suppress_deepxde() -> Generator[None, None, None]:
    """Context manager to suppress DeepXDE verbose output."""
    import deepxde as dde
    
    original_stdout_fd = os.dup(1)
    original_stderr_fd = os.dup(2)
    original_log_level = logging.getLogger("deepxde").level
    
    try:
        # Redirect file descriptors to devnull
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        os.close(devnull)
        
        # Suppress deepxde logger
        logging.getLogger("deepxde").setLevel(logging.CRITICAL)
        
        yield
    except Exception as e:
        logging.getLogger(__name__).warning(
            "DeepXDE output suppression failed: %s. Falling back to default.", e
        )
        yield  # Allow execution to continue
    finally:
        # Restore file descriptors
        os.dup2(original_stdout_fd, 1)
        os.dup2(original_stderr_fd, 2)
        os.close(original_stdout_fd)
        os.close(original_stderr_fd)
        
        # Restore logging
        logging.getLogger("deepxde").setLevel(original_log_level)
```

### 2. Progress Reporter (`src/progress.py`)

A class that wraps tqdm to display training progress. Integrates with the existing chunk-based loop in `PINNTrainer.train()`.

```python
class ProgressReporter:
    """Concise training progress display using tqdm.
    
    Attributes:
        total_iterations: Total iterations for the training run.
        bar: tqdm progress bar instance.
    """
    
    def __init__(self, total_iterations: int) -> None:
        """Initialize with total iteration count."""
    
    def update(self, chunk_iterations: int, loss: float) -> None:
        """Update progress bar by chunk_iterations, display current loss."""
    
    def finish(
        self,
        final_iteration: int,
        converged: bool,
        diverged: bool,
        pde_residual: float,
        elapsed_seconds: float,
        convergence_iteration: Optional[int] = None,
        last_loss: Optional[float] = None,
    ) -> None:
        """Close progress bar and print summary line."""
    
    def format_summary(
        self,
        final_iteration: int,
        converged: bool,
        diverged: bool,
        pde_residual: float,
        elapsed_seconds: float,
        convergence_iteration: Optional[int] = None,
        last_loss: Optional[float] = None,
    ) -> str:
        """Format the training summary as a string (testable independently)."""
```

**Summary format examples:**
- Normal completion: `✓ Training complete: 10000 iters | converged @ iter 7500 | PDE residual: 1.23e-04 | Time: 3m 42s`
- No convergence: `✓ Training complete: 10000 iters | not converged | PDE residual: 5.67e-03 | Time: 5m 10s`
- Divergence: `✗ Training halted: diverged @ iter 3200 | last loss: 1.45e+08`

**Integration point:** The `PINNTrainer.train()` method will accept an optional `progress_reporter` parameter. When provided, it calls `reporter.update()` after each chunk and `reporter.finish()` at the end.

### 3. Dashboard Output Suppression

The Streamlit dashboard (`src/app.py`) will use `suppress_deepxde()` at module load time to prevent DeepXDE messages from appearing in the rendered interface.

```python
# At the top of src/app.py, after os.environ setup:
from src.output import suppress_deepxde

with suppress_deepxde():
    import deepxde as dde
    from src.blast_pinn import ForwardBlastPINN
    from src.inverse_solver import InverseBlastPINN
    from src.plate_pinn import PlatePINN
```

This wraps all DeepXDE imports (which trigger compilation messages) in the suppression context. The Streamlit interface renders normally outside the context manager.

### 4. Google Colab Notebook (`notebooks/colab_quickstart.ipynb`)

**Cell layout:**

| Cell # | Type     | Content |
|--------|----------|---------|
| 1      | Markdown | Title, badges, brief intro |
| 2      | Code     | `!pip install -e .` + clone repo |
| 3      | Code     | GPU verification (`torch.cuda.is_available()`) with warning fallback |
| 4      | Markdown | "Data Generation" section header + explanation |
| 5      | Code     | KingeryBulmashModel demo — compute blast params for sample Z values |
| 6      | Markdown | "Forward Model Training" header |
| 7      | Code     | Train forward PINN with `suppress_deepxde()` + progress reporter |
| 8      | Markdown | "Inverse Model Training" header |
| 9      | Code     | Train inverse PINN — recover W from synthetic sensor data |
| 10     | Markdown | "Plate Response Model" header |
| 11     | Code     | Train plate PINN |
| 12     | Markdown | "Visualization" header |
| 13     | Code     | Inline overpressure-vs-time plot |
| 14     | Code     | PINN vs Friedlander comparison plot |
| 15     | Code     | Plate deflection heatmap |

**Key design choices:**
- The notebook installs the project in editable mode so `from src.X import Y` works.
- GPU detection uses `torch.cuda.is_available()` and prints a clear warning when falling back to CPU.
- All cells are self-contained — no hidden state dependencies between non-adjacent cells.
- Reduced iteration counts for demo (2000 instead of 10000) to keep Colab runtime reasonable.

### 5. Inline Visualizer (`src/notebook_viz.py`)

A lightweight module that adapts the existing `BlastVisualizer` patterns for notebook inline display.

```python
class InlineVisualizer:
    """Notebook-friendly visualization for PINN outputs.
    
    Detects environment (Jupyter/IPython vs script) and renders
    accordingly: inline for notebooks, file save for scripts.
    """
    
    @staticmethod
    def is_notebook() -> bool:
        """Detect if running in a Jupyter/IPython notebook kernel."""
    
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
        """
    
    def plot_waveform_comparison(
        self,
        t: np.ndarray,
        pinn_P: np.ndarray,
        analytical_P: np.ndarray,
        title: str = "PINN vs Friedlander",
        save_path: Optional[str] = None,
    ) -> Optional[Figure]:
        """Overlay PINN prediction vs analytical Friedlander waveform."""
    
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
        """
```

**Design decisions:**
- Separate module rather than extending `BlastVisualizer` because the existing class is oriented toward animations and HTML export. The notebook visualizer is simpler (static plots, inline rendering).
- Environment detection uses `get_ipython().__class__.__name__` check — standard pattern for Jupyter detection.
- Dual-mode (inline vs file save) controlled by environment detection + explicit `save_path` override.

### 6. README Structure

```
README.md
├── Title + badges (Python 3.10+, MIT License)
├── One-paragraph description
├── Architecture diagram (Mermaid)
│   └── Shows: DataGen → Forward/Inverse/Plate PINNs → Trainer → Visualizer/Dashboard
├── Installation
│   └── clone, venv, pip install -e ., verify with pytest
├── Usage
│   └── train.py examples, streamlit run, device selection
├── Project Structure
│   └── Tree with one-line descriptions
├── Google Colab
│   └── Link + brief instructions
└── License
```

### 7. Repository Hygiene Files

**.gitignore** — Standard Python + ML project ignores:
- `__pycache__/`, `*.pyc`, `*.pyo`
- `venv/`, `.venv/`, `env/`
- `.vscode/`, `.idea/`
- `checkpoints/`, `logs/`
- `.hypothesis/`
- `*.egg-info/`
- `.DS_Store`, `Thumbs.db`
- `dist/`, `build/`

**LICENSE** — MIT license, full text with current year and copyright holder.

**CONTRIBUTING.md** — Sections:
1. Development setup (clone, venv, pip install -e ".[dev]")
2. Running tests (`pytest`, `pytest -m property`, `pytest -m benchmark`)
3. Code style (type hints, docstrings)
4. Pull request process (branch, test, PR description)

## Data Models

No new data models are introduced. The feature uses existing dataclasses (`TrainingConfig`, `BlastParameters`, `PlateParameters`) and adds utility modules that operate on primitive types (strings, floats, iteration counts).

**New module summary:**

| Module | Inputs | Outputs |
|--------|--------|---------|
| `src/output.py` | None (context manager) | Suppressed/restored I/O state |
| `src/progress.py` | iteration count, loss float, timing | Formatted strings, tqdm display |
| `src/notebook_viz.py` | numpy arrays, float params | matplotlib Figures or PNG files |



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Output suppression round-trip restores I/O state

*For any* initial state of stdout and stderr file descriptors, entering and exiting the `suppress_deepxde` context manager (whether the body succeeds or raises) SHALL leave stdout and stderr pointing to the same file descriptors as before entry, and the `deepxde` logger level SHALL be restored to its original value.

**Validates: Requirements 1.1, 1.2, 1.3**

### Property 2: Training summary contains all required fields (normal completion)

*For any* valid combination of (final_iteration ∈ [1, 1_000_000], converged ∈ {True, False}, pde_residual ∈ (0, 1e6), elapsed_seconds ∈ (0, 86400), convergence_iteration ∈ [1, final_iteration] when converged=True), the string returned by `format_summary()` SHALL contain: the final_iteration as a substring, the pde_residual in scientific notation, and the elapsed time formatted as `Xm Ys`. When converged=True, the string SHALL additionally contain the convergence_iteration value.

**Validates: Requirements 2.3, 2.4**

### Property 3: Divergence summary contains halt iteration and last loss

*For any* valid combination of (final_iteration ∈ [1, 1_000_000], last_loss ∈ (0, 1e20)), the string returned by `format_summary()` with diverged=True SHALL contain: the substring "diverged" (case-insensitive), the final_iteration as a substring, and the last_loss value.

**Validates: Requirements 2.5**

### Property 4: Line plots have physically-labeled axes

*For any* valid time array t (monotonically increasing, positive, length ≥ 2) and corresponding pressure arrays of the same length, both `plot_overpressure()` and `plot_waveform_comparison()` SHALL return a Figure whose x-axis label contains a time unit indicator ("s") and whose y-axis label contains a pressure unit indicator ("Pa").

**Validates: Requirements 5.1, 5.2**

### Property 5: Plate heatmap has spatial axes and colorbar

*For any* valid 2D deflection array w_field (shape (nx, ny) where nx ≥ 2, ny ≥ 2), x_range and y_range as (min, max) tuples with min < max, and time_step > 0, `plot_plate_heatmap()` SHALL return a Figure containing axis labels with a length unit ("m") and at least one colorbar.

**Validates: Requirements 5.3**

### Property 6: Non-notebook mode saves valid PNG file

*For any* valid plot inputs and a specified save_path string, when `is_notebook()` returns False, calling any plot method with that save_path SHALL create a file at that path whose first 8 bytes match the PNG file signature (`\x89PNG\r\n\x1a\n`).

**Validates: Requirements 5.5**

## Error Handling

| Scenario | Handling Strategy |
|----------|-------------------|
| `suppress_deepxde` fails to redirect fds (e.g., fd limit reached) | Catch `OSError`, log warning via Python `logging`, yield without suppression — training continues with verbose output |
| `suppress_deepxde` exit fails to restore fds | Best-effort restore in `finally` block; if restore fails, reassign `sys.stdout`/`sys.stderr` to `sys.__stdout__`/`sys.__stderr__` |
| `ProgressReporter` receives NaN loss | Display "NaN" in progress bar postfix; do not crash |
| `InlineVisualizer.is_notebook()` raises (rare IPython edge case) | Catch all exceptions, default to `False` (file-save mode) |
| Colab notebook cell fails (e.g., pip install timeout) | Each cell is independent; markdown cells explain how to retry |
| `plot_plate_heatmap` receives empty array | Raise `ValueError` with descriptive message before attempting plot |

## Testing Strategy

### Unit Tests (pytest)

- **`test_output.py`**: Verify `suppress_deepxde` restores stdout/stderr, verify it catches and warns on simulated failure.
- **`test_progress.py`**: Verify `format_summary()` output for normal, converged, and diverged scenarios with specific examples. Verify `ProgressReporter.update()` advances internal state correctly.
- **`test_notebook_viz.py`**: Verify each plot method returns a valid Figure with expected axes, labels, legend entries. Verify PNG save produces valid file.
- **`test_repo_files.py`**: Smoke tests verifying `.gitignore`, `LICENSE`, `CONTRIBUTING.md`, and `README.md` contain required patterns/sections.

### Property-Based Tests (Hypothesis)

PBT applies to the pure formatting and visualization functions in this feature. The project already uses Hypothesis (in `pyproject.toml` dev dependencies).

- **Property tests for `format_summary()`**: Generate random valid combinations of iteration counts, booleans, loss values, and elapsed times. Assert required substrings are present.
- **Property tests for `suppress_deepxde` round-trip**: Generate random pre-existing logger levels, verify restoration.
- **Property tests for visualizer axis labels**: Generate random valid arrays of varying length, verify Figure annotations.
- **Property tests for PNG save**: Generate random small arrays, verify PNG signature on output file.

**Configuration:**
- Minimum 100 iterations per property test
- Each test tagged with: `Feature: repo-polish-and-colab, Property {N}: {title}`
- Use `@settings(max_examples=100)` decorator on all Hypothesis tests
- Generators use `st.integers`, `st.floats`, `st.booleans`, and `st.numpy.arrays` from Hypothesis

### Integration Tests

- **Dashboard smoke test**: Import `src/app.py` in a subprocess, capture stdout, verify no DeepXDE phrases appear.
- **Notebook validation**: Parse `notebooks/colab_quickstart.ipynb` JSON, verify cell structure matches specification.
