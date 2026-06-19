"""Pytest configuration and Hypothesis profiles for PINN Blast Surrogate tests."""

import os

# Ensure DeepXDE uses PyTorch backend (must be set before importing deepxde)
os.environ.setdefault("DDE_BACKEND", "pytorch")

from hypothesis import settings, HealthCheck

# Hypothesis profiles
# ci: Standard CI runs with 25 examples per property test
settings.register_profile(
    "ci",
    max_examples=25,
    suppress_health_check=[HealthCheck.too_slow],
)

# dev: Fast local development with 10 examples
settings.register_profile(
    "dev",
    max_examples=10,
    suppress_health_check=[HealthCheck.too_slow],
)

# thorough: Release validation with 500 examples
settings.register_profile(
    "thorough",
    max_examples=500,
    suppress_health_check=[HealthCheck.too_slow],
)

# Default to ci profile
settings.load_profile("ci")
