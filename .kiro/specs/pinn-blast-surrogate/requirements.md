# Requirements Document

## Introduction

PINN-BlastSurrogate is a Physics-Informed Neural Network surrogate model for real-time blast overpressure prediction and structural plate response analysis. The system solves the Friedlander blast wave equation as a forward problem, recovers equivalent TNT charge weight from sparse sensor data as an inverse problem, and couples blast loading to a Kirchhoff thin-plate dynamic response model. The system provides a Streamlit dashboard for interactive survivability analysis, forensic charge estimation, and digital twin integration in defense applications.

## Glossary

- **PINN**: Physics-Informed Neural Network — a neural network trained with physics-based loss terms derived from governing PDEs
- **Friedlander_Equation**: The analytical model P(t) = P_so * (1 - t/t_plus) * exp(-b*t/t_plus) governing blast overpressure decay in the positive phase
- **P_so**: Peak incident overpressure at a given standoff distance (Pa)
- **t_plus**: Positive phase duration of the blast wave (seconds)
- **b**: Waveform decay parameter in the Friedlander equation (dimensionless)
- **W**: Equivalent TNT charge weight (kg)
- **R**: Standoff distance from detonation center to target (meters)
- **Z**: Hopkinson-Cranz scaled distance, defined as Z = R / W^(1/3) (m/kg^(1/3))
- **Kingery_Bulmash_Model**: Empirical polynomial fits relating scaled distance Z to blast parameters (P_so, t_plus, impulse) per UFC 3-340-02
- **Kirchhoff_Plate_Equation**: D * nabla4(w) + rho * h * w_tt = P(x, y, t), governing thin-plate transverse deflection under dynamic loading
- **D**: Plate flexural rigidity, D = E * h^3 / (12 * (1 - nu^2))
- **w**: Transverse deflection of the plate (meters)
- **rho**: Plate material density (kg/m^3)
- **h**: Plate thickness (meters)
- **Collocation_Points**: Spatiotemporal sample points where PDE residuals are evaluated during PINN training
- **PDE_Residual**: The error of the neural network output when substituted into the governing PDE, computed via automatic differentiation
- **Transfer_Learning**: Reusing hidden-layer features from one trained PINN as initialization or input features for a second PINN
- **SNR**: Signal-to-Noise Ratio — ratio of signal power to additive Gaussian noise power
- **Forward_PINN**: The PINN solving the Friedlander equation given known blast parameters
- **Inverse_PINN**: The PINN recovering unknown blast parameters from sparse noisy sensor observations
- **Plate_PINN**: The PINN solving the Kirchhoff plate equation with blast pressure forcing
- **Dashboard**: The Streamlit web application providing interactive parameter exploration and real-time inference visualization

## Requirements

### Requirement 1: Forward Blast Pressure Prediction

**User Story:** As a defense engineer, I want the system to predict blast overpressure waveforms from known charge parameters, so that I can rapidly assess threat environments without running full hydrodynamic simulations.

#### Acceptance Criteria

1. WHEN the user provides charge weight W in [1, 1000] kg, standoff distance R in [1, 100] m, and decay parameter b in [0.1, 10.0], THE Forward_PINN SHALL compute the overpressure waveform P(t) for t in [0, t_plus] within 50ms on a single GPU
2. THE Forward_PINN SHALL enforce the Friedlander_Equation as a PDE residual loss term via automatic differentiation at no fewer than 1000 Collocation_Points sampled uniformly from the temporal domain
3. WHEN t equals zero, THE Forward_PINN SHALL satisfy the Dirichlet boundary condition P(0) = P_so with relative error less than 0.1%
4. WHEN t equals t_plus, THE Forward_PINN SHALL satisfy the terminal condition P(t_plus) = 0 with absolute error less than 1% of P_so
5. THE Forward_PINN SHALL achieve a normalized root-mean-square error less than 2% when validated against the analytical Friedlander solution across 100 parameter combinations sampled uniformly from W in [1, 1000] kg, R in [1, 100] m, and b in [0.1, 10.0]
6. THE Forward_PINN SHALL achieve peak overpressure predictions within 10% of Kingery_Bulmash_Model tabulated values for scaled distances Z in [0.5, 40] m/kg^(1/3)
7. IF the user provides W, R, or b values outside the valid input ranges, THEN THE Forward_PINN SHALL reject the input and return an error message indicating which parameter is out of range and the acceptable bounds
8. THE Forward_PINN SHALL produce predicted overpressure values P(t) that are non-negative for all t in [0, t_plus]

### Requirement 2: Inverse Charge Weight Recovery

**User Story:** As a forensic analyst, I want to recover the equivalent TNT charge weight from sparse pressure sensor measurements, so that I can characterize unknown explosive events from field data.

#### Acceptance Criteria

1. WHEN 5 to 10 synthetic pressure sensor readings with 10% SNR Gaussian noise and a known standoff distance R in [1, 100] m are provided, THE Inverse_PINN SHALL recover the equivalent TNT charge weight W with relative error less than 5% averaged over 10 independent trials with different noise realizations
2. THE Inverse_PINN SHALL treat P_so and b as trainable network parameters initialized within physically realistic bounds (P_so in [1e3, 1e8] Pa, b in [0.1, 10]) and optimized jointly with the network weights during training
3. WHEN P_so is inferred, THE Inverse_PINN SHALL compute W from the Kingery_Bulmash_Model scaling relation P_so = f(Z) = f(R / W^(1/3)) by numerical inversion with a relative tolerance of 1e-4 for scaled distances Z in [0.5, 40] m/kg^(1/3)
4. THE Inverse_PINN SHALL converge to recovered charge weight W within 5% relative error of the ground truth within 10000 training iterations for charge weights in the range [1, 1000] kg TNT equivalent
5. IF sensor data contains readings that violate physical bounds (negative overpressure during positive phase, or pressure exceeding the maximum Kingery_Bulmash_Model overpressure for Z = 0.5), THEN THE Inverse_PINN SHALL exclude those readings from the loss computation and report the count of excluded readings in the training output
6. WHEN the Inverse_PINN completes charge weight recovery, THE Inverse_PINN SHALL output the estimated W, inferred P_so, inferred b, and the final data-fitting loss value to enable the analyst to assess solution quality

### Requirement 3: Structural Plate Response Prediction

**User Story:** As a structural engineer, I want to predict the dynamic deflection of a protective plate under blast loading, so that I can assess armor panel survivability without running expensive finite element simulations.

#### Acceptance Criteria

1. WHEN the blast pressure field P(x, y, t) is provided from the Forward_PINN, THE Plate_PINN SHALL compute the transverse deflection field w(x, y, t) by solving the Kirchhoff_Plate_Equation over the spatial domain [0, a] x [0, b] (where a and b are plate dimensions) and temporal domain [0, 2 * t_plus]
2. THE Plate_PINN SHALL enforce simply-supported boundary conditions: w = 0 and the second derivative of w normal to the edge equals zero on all four plate edges, with mean absolute boundary error less than 1e-3 meters
3. THE Plate_PINN SHALL predict maximum plate deflection within 5% of the Timoshenko analytical solution for uniformly loaded simply-supported rectangular plates, validated across at least 20 parameter combinations spanning the supported plate geometry and material property ranges
4. THE Plate_PINN SHALL use Transfer_Learning by initializing hidden-layer weights from the trained Forward_PINN or by concatenating Forward_PINN hidden features as additional inputs
5. IF plate thickness h is in the range [2mm, 50mm], plate dimensions are in the range [0.3m, 3m], and material properties are within supported bounds (Young's modulus E in [60, 220] GPa, density rho in [2500, 8500] kg/m^3, Poisson's ratio nu in [0.25, 0.35]), THEN THE Plate_PINN SHALL produce deflection fields where deflection is non-negative in the loading direction and monotonically non-increasing from center to edges for symmetric loading
6. THE Plate_PINN SHALL compute the full deflection field w(x, y, t) within 100ms on a single GPU for a 50x50 spatial grid over 100 time steps
7. IF the Forward_PINN output P(x, y, t) is unavailable or contains values outside physical bounds (negative pressure during positive phase or pressure exceeding 10 * P_so), THEN THE Plate_PINN SHALL reject the input and return an error indication specifying which input validation constraint was violated

### Requirement 4: Synthetic Data Generation

**User Story:** As a researcher, I want to generate synthetic ground-truth blast and structural response data, so that I can train and validate the PINN models without requiring expensive experimental tests.

#### Acceptance Criteria

1. THE Data_Generator SHALL compute peak overpressure P_so, positive phase duration t_plus, and positive phase impulse as functions of scaled distance Z using Kingery_Bulmash_Model polynomial fits from UFC 3-340-02 for scaled distances Z in the range [0.05, 40] m/kg^(1/3)
2. THE Data_Generator SHALL produce Friedlander waveforms for charge weights W in [1, 1000] kg and standoff distances R in [1, 100] m, with the decay parameter b computed from the Kingery_Bulmash_Model impulse relation, and output at no fewer than 200 uniformly spaced time steps over the interval [0, t_plus]
3. THE Data_Generator SHALL generate synthetic sensor data by sampling the analytical Friedlander waveform at 5 to 20 configurable time points per sensor and adding Gaussian noise with configurable SNR (default 10% noise level), producing between 5 and 50 virtual sensor channels per scenario
4. THE Data_Generator SHALL produce reference plate deflection solutions using the Navier double-series analytical solution for simply-supported rectangular plates under dynamic loading, truncating the series at a sufficient number of terms such that the relative error between successive partial sums is less than 0.1%
5. WHEN generating training datasets, THE Data_Generator SHALL produce at least 1000 Collocation_Points per training scenario sampled via Latin Hypercube Sampling over the spatiotemporal domain, where one training scenario corresponds to a single combination of charge weight W, standoff distance R, and plate geometry parameters
6. IF the requested charge weight W and standoff distance R yield a scaled distance Z outside the valid Kingery_Bulmash_Model polynomial range [0.05, 40] m/kg^(1/3), THEN THE Data_Generator SHALL reject the request and return an error indication specifying the out-of-range Z value and the valid bounds

### Requirement 5: PINN Training and Loss Function

**User Story:** As a machine learning engineer, I want a well-structured multi-objective loss function with physics constraints, so that the PINN converges reliably to physically consistent solutions.

#### Acceptance Criteria

1. THE PINN_Trainer SHALL minimize the composite loss L = L_data + lambda_1 * L_PDE + lambda_2 * L_BC + lambda_3 * L_IC, where each loss term is computed as the mean-squared error over its respective point set, with default weights lambda_1 = 1.0, lambda_2 = 10.0, and lambda_3 = 10.0
2. THE PINN_Trainer SHALL compute PDE_Residual terms using PyTorch automatic differentiation (torch.autograd.grad) applied to the network output with respect to spatiotemporal inputs
3. THE PINN_Trainer SHALL support adaptive loss weighting using gradient normalization (GradNorm) that rebalances lambda values every 1000 iterations by scaling each loss weight inversely proportional to the mean gradient magnitude of that loss term with respect to the last shared layer
4. WHEN the PDE_Residual mean-squared error averaged over the last 500 iterations falls below 1e-4, THE PINN_Trainer SHALL log a convergence event to the training log file and set a convergence status flag accessible via the trainer API
5. THE PINN_Trainer SHALL use the Adam optimizer with an initial learning rate of 1e-3 and cosine annealing schedule with T_max equal to the total training iteration count (default 50000 iterations) and minimum learning rate of 1e-6
6. THE PINN_Trainer SHALL support DeepXDE as the primary PINN framework with PyTorch as the computational backend
7. IF the composite loss value becomes NaN or if the composite loss exceeds 10 times its value at iteration 1000 for more than 2000 consecutive iterations after iteration 1000, THEN THE PINN_Trainer SHALL halt training and log an error message indicating training divergence along with the iteration number and last recorded loss values

### Requirement 6: Visualization and Animation

**User Story:** As a defense analyst, I want animated visualizations of pressure fields and plate deflections, so that I can communicate blast effects to stakeholders and validate model behavior qualitatively.

#### Acceptance Criteria

1. WHEN a trained model produces a pressure field P(x, y, t), THE Visualizer SHALL generate an animated heatmap showing pressure evolution over time at a minimum frame rate of 10 fps using Matplotlib or Plotly
2. WHEN a trained model produces a deflection field w(x, y, t), THE Visualizer SHALL generate an animated heatmap showing plate deflection evolution over time at a minimum frame rate of 10 fps
3. THE Visualizer SHALL produce overlaid line plots comparing PINN predictions against analytical Friedlander solutions at specified spatial locations, with both curves plotted on the same axes and a legend distinguishing PINN from analytical
4. THE Visualizer SHALL export animations as MP4 video files (H.264 codec, minimum 720p resolution) or interactive HTML files (Plotly-based with playback controls)
5. THE Visualizer SHALL label all plots with physical units (Pa for pressure, m for deflection, s for time) and include colorbars with consistent scaling across all frames within a single animation

### Requirement 7: Interactive Dashboard

**User Story:** As an end user, I want an interactive dashboard to explore blast scenarios in real time, so that I can perform rapid what-if analyses without writing code or rerunning training scripts.

#### Acceptance Criteria

1. THE Dashboard SHALL provide slider controls for charge weight W (range 1 to 1000 kg, step 1 kg), standoff distance R (range 1 to 100 m, step 0.5 m), and plate thickness h (range 2 to 50 mm, step 1 mm)
2. WHEN the user adjusts any parameter slider, THE Dashboard SHALL update the overpressure waveform plot and deflection field heatmap within 200ms measured from the final slider position, discarding any intermediate pending computations triggered by rapid successive adjustments
3. THE Dashboard SHALL display the inferred peak overpressure P_so in Pa, positive phase duration t_plus in seconds, and maximum plate deflection in mm as numerical readouts with 3 significant figures alongside the visualizations
4. THE Dashboard SHALL provide a mode selector for switching between forward prediction (known W) and inverse estimation (unknown W from sensor data)
5. WHEN inverse estimation mode is selected, THE Dashboard SHALL provide a file upload control accepting CSV files containing time-series pressure sensor readings (columns: time in seconds, pressure in Pa) with a maximum of 10 sensor channels and a maximum file size of 5 MB
6. IF the PINN model files are not found at startup, THEN THE Dashboard SHALL display an error message indicating which model files are missing and the command required to generate them, and SHALL disable all prediction controls until valid model files are provided
7. WHEN the user switches between forward prediction mode and inverse estimation mode, THE Dashboard SHALL clear all previous prediction outputs and reset visualizations to an empty state within 200ms

### Requirement 8: Testing and Validation

**User Story:** As a quality engineer, I want automated tests verifying physics consistency and numerical accuracy, so that I can ensure model correctness across code changes and parameter ranges.

#### Acceptance Criteria

1. THE Test_Suite SHALL include unit tests verifying that the Friedlander_Equation implementation matches the analytical solution P(t) = P_so * (1 - t/t_plus) * exp(-b*t/t_plus) with relative error less than 1e-6 for at least 10 parameter combinations spanning the full valid ranges of W, R, and b
2. THE Test_Suite SHALL include property-based tests verifying PDE_Residual convergence: after training for 5000 iterations with checkpoints every 500 iterations, the mean PDE residual at the final checkpoint SHALL be at least one order of magnitude below the mean PDE residual at the first checkpoint
3. THE Test_Suite SHALL include property-based tests verifying boundary condition satisfaction: FOR ALL collocation points on the domain boundary, the boundary condition error SHALL be less than 1e-3
4. THE Test_Suite SHALL include property-based tests verifying physical consistency: FOR ALL valid input parameters with at least 50 temporal sample points per test case, the predicted overpressure P(t) SHALL be non-negative for t in [0, t_plus] and SHALL satisfy P(0) = P_so with relative error less than 0.1%
5. THE Test_Suite SHALL include benchmarks measuring single-sample inference latency as the median of 100 runs after 10 warm-up runs, with a pass criterion of less than 100ms per inference on a single GPU
6. THE Test_Suite SHALL verify round-trip consistency: encoding blast parameters into a pressure waveform via the Forward_PINN and then recovering charge weight via the Inverse_PINN SHALL produce W estimates within 10% of the original W for at least 90% of a minimum of 50 test cases spanning W in [1, 1000] kg and R in [1, 100] m
7. IF trained model files are unavailable when the test suite is invoked, THEN THE Test_Suite SHALL skip model-dependent tests and report them as skipped with a message indicating the required model file paths
