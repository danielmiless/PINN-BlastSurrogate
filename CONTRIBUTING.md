# Contributing to PINN-BlastSurrogate

Thank you for your interest in contributing! This guide covers how to set up your
development environment, run tests, and submit changes.

## Development Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/your-username/PINN-BlastSurrogate.git
   cd PINN-BlastSurrogate
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or
   venv\Scripts\activate     # Windows
   ```

3. Install the project in editable mode with dev dependencies:

   ```bash
   pip install -e ".[dev]"
   ```

This installs the project along with pytest, Hypothesis, and pytest-benchmark for
development and testing.

## Running Tests

Run the full test suite:

```bash
pytest
```

Run only property-based tests (Hypothesis):

```bash
pytest -m property
```

Run only benchmark tests:

```bash
pytest -m benchmark
```

Run a specific test file:

```bash
pytest tests/test_progress.py -v
```

## Code Style

- **Type hints**: All function signatures should include type annotations for
  parameters and return values.
- **Docstrings**: Use Google-style docstrings for all public classes, methods, and
  functions. Include a brief description, `Args:`, `Returns:`, and `Raises:` sections
  where applicable.
- **Naming conventions**: Use `snake_case` for functions and variables,
  `PascalCase` for classes.
- **Imports**: Group imports in the standard order — stdlib, third-party, local — with
  a blank line between each group.

## Pull Request Process

1. **Create a branch** from `main` with a descriptive name:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Write tests** for any new functionality. Both unit tests and property-based tests
   are encouraged.

3. **Run the full test suite** and ensure all tests pass before submitting:

   ```bash
   pytest
   ```

4. **Submit your PR** with a clear description that includes:
   - A summary of what the change does
   - Any relevant context or motivation
   - How the change was tested

5. Address any review feedback and keep your branch up to date with `main`.
