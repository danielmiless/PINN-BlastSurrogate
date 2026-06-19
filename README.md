# PINN-BlastSurrogate

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

A physics-informed neural network (PINN) surrogate system for blast overpressure prediction and structural plate response. The project implements forward modeling of Friedlander blast waveforms, inverse recovery of charge weight from sensor data, and plate deflection under blast loading — all trained using DeepXDE with PyTorch backend and visualized through an interactive Streamlit dashboard.

## Architecture

```mermaid
graph LR
    A[DataGen<br/>KingeryBulmash Model] --> B[Forward PINN<br/>Overpressure Prediction]
    A --> C[Inverse PINN<br/>Charge Weight Recovery]
    A --> D[Plate PINN<br/>Structural Response]
    B --> E[PINNTrainer<br/>Training Orchestrator]
    C --> E
    D --> E
    E --> F[Visualizer<br/>Streamlit Dashboard]
    E --> G[InlineVisualizer<br/>Notebook Plots]
```

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/PINN-BlastSurrogate.git
cd PINN-BlastSurrogate

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install in editable mode
pip install -e .

# Install dev dependencies (for testing)
pip install -e ".[dev]"

# Verify the installation
pytest
```

## Usage

### Training Models

```bash
# Train the forward blast overpressure model
python train.py --mode forward

# Train the inverse charge weight recovery model
python train.py --mode inverse

# Train the plate deflection model
python train.py --mode plate

# Train all models sequentially
python train.py --mode all
```

### Device Selection

By default, training uses CUDA if available and falls back to CPU automatically.

```bash
# Force CPU training
python train.py --mode forward --device cpu

# Explicitly request GPU (falls back to CPU if unavailable)
python train.py --mode forward --device cuda
```

### Streamlit Dashboard

```bash
streamlit run src/app.py
```

## Project Structure

```text
PINN-BlastSurrogate/
├── train.py                 # CLI entry point for model training
├── pyproject.toml           # Project metadata and dependencies
├── src/
│   ├── __init__.py
│   ├── app.py              # Streamlit interactive dashboard
│   ├── blast_pinn.py       # Forward blast PINN model definition
│   ├── data_gen.py         # Kingery-Bulmash data generation
│   ├── inverse_solver.py   # Inverse PINN for charge weight recovery
│   ├── models.py           # Dataclasses (TrainingConfig, BlastParameters, etc.)
│   ├── notebook_viz.py     # Inline visualizer for notebook environments
│   ├── output.py           # DeepXDE output suppression context manager
│   ├── plate_pinn.py       # Plate deflection PINN model
│   ├── progress.py         # Training progress reporter (tqdm-based)
│   ├── trainer.py          # PINNTrainer training orchestrator
│   └── visualize.py        # BlastVisualizer for animations and HTML export
├── notebooks/
│   └── colab_quickstart.ipynb  # Google Colab GPU notebook
├── tests/                   # Unit, property-based, and integration tests
├── checkpoints/             # Saved model checkpoints (generated)
├── logs/                    # Training logs (generated)
├── .gitignore
├── LICENSE
└── CONTRIBUTING.md
```

## Google Colab

Run the project on free GPU hardware using the Colab notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/PINN-BlastSurrogate/blob/main/notebooks/colab_quickstart.ipynb)

The notebook provides a guided walkthrough of the full pipeline — data generation, model training (forward, inverse, plate), and inline visualization — with GPU acceleration and no local setup required.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
