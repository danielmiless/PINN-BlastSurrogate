# Implementation Plan: PINN Blast Surrogate

## Overview

This plan implements a physics-informed neural network surrogate model for blast overpressure prediction, inverse charge weight recovery, and structural plate response. The implementation follows a bottom-up approach: data generation layer first, then forward/inverse/plate PINNs, training orchestration, visualization, and finally the Streamlit dashboard. Property-based tests validate correctness properties throughout.

## Tasks

- [x] 1. Set up project structure, dependencies, and data models
  - [x] 1.1 Create project structure and install dependencies
    - Create `src/` directory with `__init__.py` for each module
    - Create `pyproject.toml` with dependencies: deepxde, torch, numpy, scipy, matplotlib, plotly, streamlit, pytest, hypothesis, pytest-benchmark
    - Create `tests/` directory with `__init__.py` and `conftest.py`
    - Configure Hypothesis profiles in `conftest.py`: `ci` (100 examples), `dev` (30 examples), `thorough` (500 examples)
    - Create pytest markers: `property`, `integration`, `benchmark`
    - _Requirements: 5.6, 8.1_

  - [x] 1.2 Define core data models and dataclasses
    - Create `src/models.py` with `BlastParameters`, `PlateParameters`, `TrainingConfig`, `ForwardTrainingData`, `InverseTrainingData`, `PlateTrainingData`, `ModelCheckpoint`, `ForwardResult`, `InverseResult`, `PlateResult` dataclasses
    - Implement input range validation methods on `BlastParameters` and `PlateParameters`
    - Include computed property for scaled distance Z on `BlastParameters`
    - _Requirements: 1.7, 3.5, 4.6_

- [x] 2. Implement synthetic data generation module (`data_gen.py`)
  - [x] 2.1 Implement Kingery-Bulmash empirical model
    - Create `src/data_gen.py` with `KingeryBulmashModel` class
    - Implement `compute_blast_params(Z)` using UFC 3-340-02 polynomial fits for P_so, t_plus, impulse
    - Implement `invert_P_so_to_W(P_so, R, tol=1e-4)` via scipy root-finding (Brent's method)
    - Validate Z ∈ [0.05, 40] with descriptive ValueError on out-of-range
    - _Requirements: 4.1, 2.3, 4.6_

  - [x] 2.2 Write property test for KB monotonicity (Property 9)
    - **Property 9: Kingery-Bulmash Model Monotonicity**
    - Test that for Z1 < Z2 in [0.05, 40], P_so(Z1) > P_so(Z2) and all outputs are strictly positive
    - Use `hypothesis.strategies.floats` for Z values within valid range
    - **Validates: Requirements 4.1**

  - [x] 2.3 Write property test for KB round-trip inversion (Property 4)
    - **Property 4: Kingery-Bulmash Inversion Round-Trip**
    - Test that computing P_so from (W, R) then inverting back recovers W with |W_recovered - W|/W < 1e-4
    - Use `hypothesis.strategies.floats` for W ∈ [1, 1000], R ∈ [1, 100] filtered to Z ∈ [0.5, 40]
    - **Validates: Requirements 2.3**

  - [x] 2.4 Write property test for Z range validation (Property 10)
    - **Property 10: Data Generator Scaled Distance Validation**
    - Test that (W, R) yielding Z outside [0.05, 40] raises ValueError with correct message
    - Use strategies generating out-of-range Z values
    - **Validates: Requirements 4.6**

  - [x] 2.5 Implement Friedlander waveform generator
    - Implement `DataGenerator.generate_friedlander_waveform(params, n_timesteps=200)` returning (t_array, P_array)
    - Use analytical formula: P_so × (1 - t/t_plus) × exp(-b × t/t_plus)
    - Ensure minimum 200 uniformly spaced time steps
    - _Requirements: 4.2, 8.1_

  - [x] 2.6 Write property test for Friedlander accuracy (Property 14)
    - **Property 14: Friedlander Implementation Accuracy**
    - Test that for random (P_so, t_plus, b, t) the implementation matches analytical formula with relative error < 1e-6
    - Use `hypothesis.strategies.floats` for P_so > 0, t_plus > 0, b > 0, t ∈ [0, t_plus]
    - **Validates: Requirements 8.1**

  - [x] 2.7 Implement sensor data generator and collocation point sampling
    - Implement `DataGenerator.generate_sensor_data(params, n_sensors, n_samples_per_sensor, snr_db)` with additive Gaussian noise
    - Implement `DataGenerator.generate_collocation_points(domain_bounds, n_points)` with Latin Hypercube Sampling via `scipy.stats.qmc.LatinHypercube`
    - _Requirements: 4.3, 4.5_

  - [x] 2.8 Write property test for sensor noise statistics (Property 11)
    - **Property 11: Sensor Noise Statistics Consistency**
    - Test that noise variance matches specified SNR within 20% relative tolerance over 100+ samples
    - Use strategies for random waveforms and SNR levels
    - **Validates: Requirements 4.3**

  - [x] 2.9 Implement Navier series plate deflection reference
    - Implement `DataGenerator.generate_plate_reference(plate_params, blast_params, nx, ny, nt, n_series_terms)` using Navier double-series for simply-supported plates
    - Truncate series when relative difference between last two partial sums < 0.1%
    - _Requirements: 4.4_

  - [x] 2.10 Write property test for Navier series convergence (Property 15)
    - **Property 15: Navier Series Convergence**
    - Test that for random valid plate parameters the series converges with relative difference < 0.1% between last two partial sums
    - Use strategies for plate dimensions, thickness, and material properties within supported ranges
    - **Validates: Requirements 4.4**

- [x] 3. Checkpoint — Verify data generation layer
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Implement Forward Blast PINN (`blast_pinn.py`)
  - [x] 4.1 Implement ForwardBlastPINN class
    - Create `src/blast_pinn.py` with `ForwardBlastPINN` class
    - Implement `__init__` with configurable layer sizes, activation, and device
    - Implement `validate_inputs(W, R, b)` raising ValueError for out-of-range parameters
    - Implement `build_model(W, R, b)` constructing DeepXDE model with TimeDomain, PDE residual (Friedlander ODE), Dirichlet BC at t=0, terminal condition at t_plus
    - Implement `predict(t)` and `predict_field(x, y, t)` for inference with spherical decay assumption
    - Implement `get_hidden_features(inputs)` for transfer learning
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.7, 1.8_

  - [x] 4.2 Write property test for Forward PINN input validation (Property 3)
    - **Property 3: Forward PINN Input Validation**
    - Test that parameters outside valid ranges (W ∉ [1,1000], R ∉ [1,100], b ∉ [0.1,10]) raise ValueError
    - Use strategies generating at least one out-of-range value per tuple
    - **Validates: Requirements 1.7**

  - [x] 4.3 Write property test for Forward PINN boundary conditions (Property 1)
    - **Property 1: Forward PINN Boundary Condition Satisfaction**
    - Test that P(0) = P_so with relative error < 0.1% and P(t_plus) = 0 with absolute error < 1% of P_so
    - Use strategies for W ∈ [1,1000], R ∈ [1,100], b ∈ [0.1,10.0]
    - Mark with `@pytest.mark.skipif` for missing trained model
    - **Validates: Requirements 1.3, 1.4**

  - [x] 4.4 Write property test for non-negative overpressure (Property 2)
    - **Property 2: Forward PINN Non-Negative Overpressure**
    - Test that for valid (W, R, b) and random t ∈ [0, t_plus], P(t) >= 0
    - Mark with `@pytest.mark.skipif` for missing trained model
    - **Validates: Requirements 1.8**

- [x] 5. Implement Inverse Charge Weight Recovery (`inverse_solver.py`)
  - [x] 5.1 Implement InverseBlastPINN class
    - Create `src/inverse_solver.py` with `InverseBlastPINN` class
    - Implement `__init__` with trainable `dde.Variable` for P_so and b
    - Implement `validate_sensor_data(sensor_data, R)` filtering physically invalid readings (negative P during positive phase, P > KB max for Z=0.5)
    - Implement `build_model(sensor_data, R)` with PDE residual + data loss + physics constraints
    - Implement `recover_charge_weight(sensor_data, R, max_iterations)` returning dict with W_estimated, P_so_inferred, b_inferred, final_loss, excluded_readings
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [x] 5.2 Write property test for sensor data filtering (Property 5)
    - **Property 5: Sensor Data Physical Bounds Filtering**
    - Test that arrays with known invalid entries (negative P, P > KB max) are filtered correctly with exact excluded count
    - Use `hypothesis.strategies.arrays` with known invalid entries injected
    - **Validates: Requirements 2.5**

- [x] 6. Implement Plate PINN (`plate_pinn.py`)
  - [x] 6.1 Implement PlatePINN class
    - Create `src/plate_pinn.py` with `PlatePINN` class
    - Implement `__init__` with optional `forward_pinn` for transfer learning
    - Implement `validate_inputs(plate_params, pressure_field)` checking physical bounds
    - Implement `build_model(plate_params, pressure_field)` with Rectangle × TimeDomain geometry, Kirchhoff PDE residual (D∇⁴w + ρh·w_tt = P), simply-supported BCs, zero ICs
    - Implement `predict(x, y, t)` returning deflection field of shape (nx, ny, nt)
    - _Requirements: 3.1, 3.2, 3.4, 3.5, 3.6, 3.7_

  - [x] 6.2 Write property test for plate boundary condition satisfaction (Property 6)
    - **Property 6: Plate PINN Boundary Condition Satisfaction**
    - Test that for random plate params and boundary points, |w| < 1e-3 meters
    - Mark with `@pytest.mark.skipif` for missing trained model
    - **Validates: Requirements 3.2**

  - [x] 6.3 Write property test for deflection monotonicity (Property 7)
    - **Property 7: Plate Deflection Monotonicity Under Symmetric Loading**
    - Test that w is non-negative in loading direction and monotonically non-increasing from center to edges
    - Use strategies for plate params with symmetric loading, radial sampling paths
    - Mark with `@pytest.mark.skipif` for missing trained model
    - **Validates: Requirements 3.5**

  - [x] 6.4 Write property test for plate input validation (Property 8)
    - **Property 8: Plate PINN Input Validation**
    - Test that pressure fields with negative values or values > 10×P_so raise ValueError
    - Use strategies generating arrays with at least one violation
    - **Validates: Requirements 3.7**

- [x] 7. Checkpoint — Verify model layer
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement Training Orchestrator (`trainer.py`)
  - [x] 8.1 Implement PINNTrainer class
    - Create `src/trainer.py` with `PINNTrainer` class
    - Implement `__init__(config, log_dir)` with TrainingConfig dataclass from models.py
    - Implement `train(model)` with Adam optimizer, cosine annealing (T_max=max_iterations, eta_min=lr_min), GradNorm rebalancing every gradnorm_interval, convergence/divergence monitoring
    - Implement `compute_gradnorm_weights(model, losses)` rebalancing lambda values by inverse gradient magnitude
    - Implement `check_convergence(loss_history)` returning True when mean of last window < threshold
    - Implement `check_divergence(current_loss, baseline_loss, iteration)` detecting NaN or sustained loss explosion
    - Handle gradient clipping (max_norm=1.0) on NaN gradients
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [x] 8.2 Write property test for convergence detection (Property 12)
    - **Property 12: Convergence Detection Correctness**
    - Test that loss histories with mean of last 500 < 1e-4 trigger convergence, and those >= 1e-4 do not
    - Use strategies generating loss history sequences (both converging and non-converging)
    - **Validates: Requirements 5.4**

  - [x] 8.3 Write property test for divergence detection (Property 13)
    - **Property 13: Divergence Detection Correctness**
    - Test that NaN loss or loss > 10× baseline for 2000+ consecutive iterations after iter 1000 triggers halt
    - Test that normal histories do not trigger
    - Use strategies generating various loss trajectories
    - **Validates: Requirements 5.7**

- [x] 9. Checkpoint — Verify training layer
  - Ensure all tests pass, ask the user if questions arise.

- [x] 10. Implement Visualization Engine (`visualize.py`)
  - [x] 10.1 Implement BlastVisualizer class
    - Create `src/visualize.py` with `BlastVisualizer` class
    - Implement `animate_pressure_field(P_field, t_array, fps, output_path)` with Matplotlib FuncAnimation, H.264 codec, minimum 720p
    - Implement `animate_deflection_field(w_field, t_array, fps, output_path)` with consistent colorbar scaling
    - Implement `plot_waveform_comparison(t, pinn_P, analytical_P, title)` with overlaid lines, legend, physical units (Pa, s)
    - Implement `export_html(fig, output_path)` for Plotly interactive HTML with playback controls
    - Ensure all plots include physical units (Pa, m, s) and colorbars
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [x] 10.2 Write unit tests for visualization module
    - Test that animate functions produce output files at specified paths
    - Test that plot functions return Figure objects with correct axis labels and units
    - Test HTML export produces valid HTML file with playback controls
    - _Requirements: 6.1, 6.4, 6.5_

- [x] 11. Implement Streamlit Dashboard (`app.py`)
  - [x] 11.1 Implement BlastDashboard class and main app
    - Create `src/app.py` with `BlastDashboard` class
    - Implement `validate_model_availability()` checking for model checkpoint files
    - Implement `render_forward_mode()` with sliders for W (1-1000 kg, step 1), R (1-100 m, step 0.5), h (2-50 mm, step 1), calling forward and plate PINNs, displaying waveform plots and deflection heatmaps
    - Implement `render_inverse_mode()` with CSV file upload (max 10 sensor columns, max 5 MB), recovered W display, comparison plots
    - Implement mode selector (forward/inverse) that clears previous outputs on switch
    - Display numerical readouts: P_so (Pa), t_plus (s), max deflection (mm) with 3 significant figures
    - Show error message with re-training command if model files missing, disable prediction controls
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

  - [x] 11.2 Write unit tests for dashboard logic
    - Test slider range configurations match requirements
    - Test CSV validation logic (column count, file size limits)
    - Test model availability check returns correct status and missing file list
    - Test mode switching clears state
    - _Requirements: 7.1, 7.5, 7.6, 7.7_

- [x] 12. Wire components together and implement end-to-end pipeline
  - [x] 12.1 Create training entry point script
    - Create `train.py` CLI script with argparse for `--mode` (forward, inverse, plate, all)
    - Wire DataGenerator → TrainingData → PINNTrainer → ModelCheckpoint save
    - Implement checkpoint save/load using torch.save/torch.load with ModelCheckpoint dataclass
    - Support `--device` flag for GPU/CPU selection with automatic fallback
    - _Requirements: 5.6, 7.6_

  - [x] 12.2 Wire dashboard to trained models
    - Connect `app.py` to load checkpoints from `./checkpoints/` directory
    - Wire forward mode: slider → BlastParameters → ForwardBlastPINN.predict → PlatePINN.predict → BlastVisualizer.plot
    - Wire inverse mode: CSV upload → validate_sensor_data → InverseBlastPINN.recover → ForwardBlastPINN.predict → comparison plot
    - Implement graceful degradation: CPU fallback warning, Plotly fallback to Matplotlib
    - _Requirements: 7.2, 7.4, 7.6_

  - [x] 12.3 Write integration tests for end-to-end pipeline
    - Test forward accuracy: NRMSE < 2% vs analytical over sample param combinations
    - Test KB accuracy: peak P_so within 10% of KB for Z ∈ [0.5, 40]
    - Test round-trip: Forward→Inverse recovers W within 10% for 90% of cases
    - Mark with `@pytest.mark.integration` and `@pytest.mark.skipif` for missing models
    - _Requirements: 1.5, 1.6, 2.1, 8.6_

- [x] 13. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property-based tests (P1–P15) validate universal correctness properties from the design document
- Tests requiring trained model files use `@pytest.mark.skipif` and print the required training command when skipped
- Hypothesis profiles: use `--hypothesis-profile=ci` in CI (100 examples), `dev` locally (30), `thorough` for release validation (500)
- All property tests are in `tests/test_*_props.py` files; unit tests in `tests/test_*.py`
- The training entry point (`train.py`) must be run before integration tests or dashboard usage

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2"] },
    { "id": 1, "tasks": ["2.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "2.4", "2.5"] },
    { "id": 3, "tasks": ["2.6", "2.7"] },
    { "id": 4, "tasks": ["2.8", "2.9"] },
    { "id": 5, "tasks": ["2.10"] },
    { "id": 6, "tasks": ["4.1", "5.1", "6.1"] },
    { "id": 7, "tasks": ["4.2", "4.3", "4.4", "5.2", "6.2", "6.3", "6.4"] },
    { "id": 8, "tasks": ["8.1"] },
    { "id": 9, "tasks": ["8.2", "8.3"] },
    { "id": 10, "tasks": ["10.1"] },
    { "id": 11, "tasks": ["10.2", "11.1"] },
    { "id": 12, "tasks": ["11.2", "12.1"] },
    { "id": 13, "tasks": ["12.2"] },
    { "id": 14, "tasks": ["12.3"] }
  ]
}
```
