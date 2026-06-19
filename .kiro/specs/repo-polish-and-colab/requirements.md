# Requirements Document

## Introduction

This feature improves the PINN-BlastSurrogate repository for open-source collaboration and usability. It addresses three areas: (1) cleaning up noisy training output from DeepXDE so users see concise progress instead of repeated compilation messages, (2) providing a ready-to-use Google Colab notebook with GPU support and inline visualizations, and (3) organizing the repository with professional documentation, proper ignore rules, and contributor guidance.

## Glossary

- **Training_Script**: The `train.py` CLI entry point that orchestrates PINN model training via PINNTrainer.
- **PINNTrainer**: The `src/trainer.py` class that executes multi-objective training loops using DeepXDE.
- **Dashboard**: The Streamlit-based interactive visualization application (`src/app.py`).
- **Colab_Notebook**: A Jupyter notebook (`.ipynb`) designed to run in Google Colab with GPU acceleration.
- **Progress_Reporter**: A module or mechanism that displays training progress to the user in a concise, structured format.
- **README**: The top-level `README.md` file describing the project for open-source viewers.
- **DeepXDE_Output**: The verbose logging and compilation messages produced by the DeepXDE library during model compilation and training.
- **Inline_Visualizer**: A visualization module that renders plots directly in notebook cells using matplotlib or plotly instead of Streamlit.

## Requirements

### Requirement 1: Suppress DeepXDE Verbose Output During Training

**User Story:** As a developer training PINN models, I want the training script to suppress DeepXDE's repeated "Compiling model..." and other verbose messages, so that I can see meaningful progress without noise.

#### Acceptance Criteria

1. WHEN training is initiated, THE Training_Script SHALL suppress DeepXDE_Output compilation messages (including "Compiling model..." and backend initialization messages emitted during `model.compile()`) so they do not appear on stdout or stderr.
2. WHEN training is initiated, THE Training_Script SHALL suppress DeepXDE_Output iteration-level log messages (per-iteration loss and metric printouts emitted during `model.train()`) so they do not appear on stdout or stderr.
3. WHILE DeepXDE_Output suppression is active, THE Training_Script SHALL continue to emit its own informational messages (progress output, checkpoint notifications, and training summaries) to stdout without interference.
4. IF DeepXDE_Output suppression fails due to an unexpected logging configuration or runtime error, THEN THE Training_Script SHALL fall back to default DeepXDE behavior and emit a warning message to the Python logging system indicating suppression was unsuccessful.

### Requirement 2: Display Concise Training Progress

**User Story:** As a developer training PINN models, I want to see a concise progress display showing iteration count, loss values, and estimated time remaining, so that I can monitor training without reading verbose logs.

#### Acceptance Criteria

1. WHILE training is in progress, THE Progress_Reporter SHALL display a progress bar showing current iteration, total iterations, percentage complete, and estimated time remaining (ETA).
2. WHILE training is in progress, THE Progress_Reporter SHALL display the current total loss value updated at the end of each training chunk (default every 1000 iterations).
3. WHEN training completes normally (without divergence), THE Progress_Reporter SHALL display a summary line containing the final iteration count, whether convergence was achieved, the final PDE residual loss, and the total elapsed training time formatted as minutes and seconds.
4. WHEN training completes with convergence, THE Progress_Reporter SHALL include the convergence iteration in the summary line.
5. WHEN training is halted due to divergence, THE Progress_Reporter SHALL display a summary indicating divergence with the halt iteration and last recorded loss value.

### Requirement 3: Clean Dashboard Output

**User Story:** As a user running the Streamlit dashboard, I want the interface to be free of debug output and DeepXDE compilation messages, so that I see only the intended visualization interface.

#### Acceptance Criteria

1. WHEN the Dashboard loads, THE Dashboard SHALL suppress DeepXDE_Output messages from appearing in the Streamlit interface rendered area by redirecting or silencing DeepXDE logging and stdout/stderr output produced during library import and model loading.
2. THE Dashboard SHALL display only Streamlit UI components (widgets, metrics, charts, headers, and user-triggered error/warning/success messages) without any interleaved text originating from third-party library logging, Python warnings, or print statements.
3. IF DeepXDE_Output suppression fails due to an unexpected logging configuration or runtime error, THEN THE Dashboard SHALL still render the Streamlit interface without crashing.
4. WHEN a user inspects the Dashboard rendered page after loading completes, THE Dashboard SHALL show zero lines of text containing DeepXDE compilation phrases such as "Compiling model", "Training model", or backend initialization messages.

### Requirement 4: Google Colab Notebook

**User Story:** As a researcher without a local GPU, I want a ready-to-use Colab notebook that installs dependencies, trains models, and displays results inline, so that I can use the project with remote GPU acceleration.

#### Acceptance Criteria

1. THE Colab_Notebook SHALL contain an initial cell that installs all project dependencies listed in `pyproject.toml` using pip, including the project itself in editable mode.
2. THE Colab_Notebook SHALL contain a cell that clones the project repository from GitHub so that source modules are importable.
3. THE Colab_Notebook SHALL contain cells organized in a sequential workflow: setup, GPU verification, data generation demo, model training (forward, inverse, plate), inference demo, and visualization.
4. WHEN executed in Google Colab with a GPU runtime, THE Colab_Notebook SHALL detect and utilize the available CUDA GPU for model training by passing `--device cuda` to the training functions.
5. IF no CUDA GPU is available in the Colab environment, THEN THE Colab_Notebook SHALL fall back to CPU execution and display a warning message indicating GPU is unavailable and training will be slower.
6. THE Colab_Notebook SHALL render all visualization outputs inline using matplotlib and plotly instead of launching a Streamlit server.
7. THE Colab_Notebook SHALL include markdown cells with section headers and explanatory text before each code cell so that a new user can follow the entire workflow without external documentation.

### Requirement 5: Inline Visualization for Notebook Environments

**User Story:** As a Colab user, I want inline plots of blast overpressure predictions and plate displacement results, so that I can interpret model outputs without needing Streamlit.

#### Acceptance Criteria

1. THE Inline_Visualizer SHALL produce a 2D overpressure-vs-time line plot for forward model predictions given blast parameters (W, R, b), with axes labeled in physical units (Pa, s).
2. THE Inline_Visualizer SHALL produce a 2D line plot comparing PINN-predicted vs. analytical Friedlander waveforms for validation, with a legend distinguishing each curve.
3. THE Inline_Visualizer SHALL produce a heatmap of plate deflection at a specified time step, with axes in meters and a colorbar in meters or millimeters.
4. WHEN called from a Jupyter notebook environment (detected via IPython kernel), THE Inline_Visualizer SHALL render plots inline within the notebook cell output using `%matplotlib inline` or plotly's notebook renderer.
5. WHEN called from a non-notebook environment, THE Inline_Visualizer SHALL save plots to a specified file path in PNG format instead of rendering inline.

### Requirement 6: Professional README

**User Story:** As an open-source viewer, I want a comprehensive README that explains the project, shows the architecture, and provides installation and usage instructions, so that I can understand and use the project quickly.

#### Acceptance Criteria

1. THE README SHALL contain a project title, a one-paragraph description of the PINN blast surrogate system, and badges for Python version and license type.
2. THE README SHALL contain an architecture overview section with a diagram (Mermaid or image) showing the relationship between data generation, forward/inverse/plate PINNs, training orchestrator, and visualization/dashboard layers.
3. THE README SHALL contain an installation section with step-by-step commands for cloning the repository, creating a virtual environment, installing dependencies via `pip install -e .`, and verifying the installation.
4. THE README SHALL contain a usage section with example commands for training each model mode (`python train.py --mode forward|inverse|plate|all`) and launching the dashboard (`streamlit run src/app.py`).
5. THE README SHALL contain a project structure section listing each top-level directory and key source file with a one-line description of its purpose.
6. THE README SHALL contain a section titled "Google Colab" linking to the Colab_Notebook with a brief explanation of how to use it for GPU-accelerated training.

### Requirement 7: Repository Hygiene Files

**User Story:** As a contributor or viewer, I want proper .gitignore, LICENSE, and contributing guidelines, so that the repository follows open-source best practices and I know how to participate.

#### Acceptance Criteria

1. THE repository SHALL contain a `.gitignore` file that excludes Python bytecode (`__pycache__/`, `*.pyc`), virtual environments (`venv/`, `.venv/`), IDE files (`.vscode/`, `.idea/`), ML artifacts (`checkpoints/`, `logs/`), Hypothesis database (`.hypothesis/`), egg-info directories (`*.egg-info/`), and OS-specific files (`.DS_Store`, `Thumbs.db`).
2. THE repository SHALL contain a `LICENSE` file with the full text of the MIT license including the current year and copyright holder name.
3. THE repository SHALL contain a `CONTRIBUTING.md` file that describes how to set up a development environment, run the test suite, and submit pull requests.
4. THE `.gitignore` file SHALL NOT exclude source code files (`.py`), configuration files (`pyproject.toml`, `*.toml`), documentation files (`*.md`), or notebook files (`*.ipynb`).
