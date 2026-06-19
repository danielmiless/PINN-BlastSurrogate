"""Training entry point for PINN Blast Surrogate.

CLI script that wires DataGenerator → TrainingData → PINNTrainer → ModelCheckpoint save.
Supports forward, inverse, plate, and all training modes with device selection.

Usage:
    python train.py --mode forward --device cpu
    python train.py --mode all
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure DeepXDE uses PyTorch backend (must be set before importing deepxde)
os.environ.setdefault("DDE_BACKEND", "pytorch")
from datetime import datetime
from typing import Any, Dict

import numpy as np
import torch

from src.data_gen import KingeryBulmashModel, DataGenerator
from src.blast_pinn import ForwardBlastPINN
from src.inverse_solver import InverseBlastPINN
from src.plate_pinn import PlatePINN
from src.trainer import PINNTrainer
from src.output import suppress_deepxde
from src.models import (
    TrainingConfig,
    BlastParameters,
    PlateParameters,
    ModelCheckpoint,
)

CHECKPOINT_DIR = "./checkpoints"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train PINN Blast Surrogate models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python train.py --mode forward --device cpu
  python train.py --mode inverse
  python train.py --mode plate
  python train.py --mode all
""",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["forward", "inverse", "plate", "all"],
        required=True,
        help="Training mode: forward, inverse, plate, or all.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default="cuda",
        help="Device for training (default: cuda with automatic fallback to cpu).",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    """Resolve the compute device with automatic fallback.

    Args:
        requested: The requested device ('cuda' or 'cpu').

    Returns:
        The resolved device string. Falls back to 'cpu' if CUDA is unavailable.
    """
    if requested == "cuda" and not torch.cuda.is_available():
        print("[INFO] CUDA not available, falling back to CPU.")
        return "cpu"
    return requested


def save_checkpoint(checkpoint: ModelCheckpoint, path: str) -> None:
    """Save a ModelCheckpoint to disk using torch.save.

    Args:
        checkpoint: The ModelCheckpoint dataclass to serialize.
        path: File path for the checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model_state_dict": checkpoint.model_state_dict,
        "training_config": vars(checkpoint.training_config),
        "loss_history": checkpoint.loss_history,
        "metadata": checkpoint.metadata,
    }
    if checkpoint.optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = checkpoint.optimizer_state_dict
    if checkpoint.blast_params is not None:
        payload["blast_params"] = vars(checkpoint.blast_params)
    if checkpoint.plate_params is not None:
        payload["plate_params"] = vars(checkpoint.plate_params)
    if checkpoint.trainable_params is not None:
        payload["trainable_params"] = checkpoint.trainable_params
    if checkpoint.convergence_iteration is not None:
        payload["convergence_iteration"] = checkpoint.convergence_iteration

    torch.save(payload, path)
    print(f"[INFO] Checkpoint saved to {path}")


def load_checkpoint(path: str) -> Dict[str, Any]:
    """Load a checkpoint from disk using torch.load.

    Args:
        path: File path to the checkpoint.

    Returns:
        Dictionary with checkpoint contents.
    """
    return torch.load(path, map_location="cpu")


def train_forward(device: str) -> None:
    """Train the forward blast PINN model.

    Generates training data using DataGenerator and KingeryBulmashModel,
    builds the ForwardBlastPINN, trains with PINNTrainer, and saves checkpoint.

    Args:
        device: Compute device ('cuda' or 'cpu').
    """
    print("\n=== Training Forward Blast PINN ===")

    # Reference blast parameters: W=10kg TNT, R=5m
    W, R, b = 10.0, 5.0, 1.5
    kb_model = KingeryBulmashModel()
    Z = R / (W ** (1.0 / 3.0))
    blast_params = kb_model.compute_blast_params(Z)
    # Override W, R, b for our scenario
    blast_params = BlastParameters(
        W=W, R=R, Z=Z,
        P_so=blast_params.P_so,
        t_plus=blast_params.t_plus,
        b=b,
        impulse=blast_params.impulse,
    )

    print(f"  Blast parameters: W={W}kg, R={R}m, Z={Z:.3f}, P_so={blast_params.P_so:.0f}Pa")

    # Build the forward PINN and train (suppress DeepXDE verbose output)
    pinn = ForwardBlastPINN(device=device)
    config = TrainingConfig(max_iterations=10000, learning_rate=1e-3)
    trainer = PINNTrainer(config=config, log_dir="./logs/forward")

    with suppress_deepxde():
        model = pinn.build_model(W=W, R=R, b=b)
        result = trainer.train(model)

    print(f"  Training complete: converged={result['converged']}, "
          f"final_iter={result['final_iteration']}")

    # Save checkpoint
    checkpoint = ModelCheckpoint(
        model_state_dict=model.net.state_dict(),
        optimizer_state_dict=None,
        training_config=config,
        loss_history=result["loss_history"],
        convergence_iteration=result.get("convergence_iteration"),
        blast_params=blast_params,
        plate_params=None,
        trainable_params=None,
        metadata={
            "timestamp": datetime.now().isoformat(),
            "mode": "forward",
            "device": device,
            "converged": result["converged"],
            "final_iteration": result["final_iteration"],
        },
    )
    save_checkpoint(checkpoint, os.path.join(CHECKPOINT_DIR, "forward_model.pt"))


def train_inverse(device: str) -> None:
    """Train the inverse blast PINN model.

    Generates synthetic sensor data from a known blast waveform, builds the
    InverseBlastPINN, trains to recover charge weight, and saves checkpoint.

    Args:
        device: Compute device ('cuda' or 'cpu').
    """
    print("\n=== Training Inverse Blast PINN ===")

    # Ground truth: W=10kg TNT, R=5m
    W_true, R = 10.0, 5.0
    kb_model = KingeryBulmashModel()
    Z = R / (W_true ** (1.0 / 3.0))
    blast_params = kb_model.compute_blast_params(Z)
    blast_params = BlastParameters(
        W=W_true, R=R, Z=Z,
        P_so=blast_params.P_so,
        t_plus=blast_params.t_plus,
        b=blast_params.b,
        impulse=blast_params.impulse,
    )

    # Generate synthetic sensor data
    data_gen = DataGenerator()
    sensor_data = data_gen.generate_sensor_data(
        blast_params, n_sensors=10, n_samples_per_sensor=20, snr_db=20.0
    )

    print(f"  Ground truth: W={W_true}kg, R={R}m, P_so={blast_params.P_so:.0f}Pa")

    # Build and train inverse PINN (suppress DeepXDE verbose output)
    inverse_pinn = InverseBlastPINN(device=device)
    with suppress_deepxde():
        results = inverse_pinn.recover_charge_weight(
            sensor_data=sensor_data, R=R, max_iterations=10000
        )

    print(f"  Recovered: W={results['W_estimated']:.2f}kg, "
          f"P_so={results['P_so_inferred']:.0f}Pa, "
          f"b={results['b_inferred']:.3f}")

    # Build training config for metadata
    config = TrainingConfig(max_iterations=10000, learning_rate=1e-3)

    # Save checkpoint
    checkpoint = ModelCheckpoint(
        model_state_dict=inverse_pinn.model.net.state_dict(),
        optimizer_state_dict=None,
        training_config=config,
        loss_history={"final_loss": [results["final_loss"]]},
        convergence_iteration=None,
        blast_params=blast_params,
        plate_params=None,
        trainable_params={
            "P_so_inferred": results["P_so_inferred"],
            "b_inferred": results["b_inferred"],
            "W_estimated": results["W_estimated"],
        },
        metadata={
            "timestamp": datetime.now().isoformat(),
            "mode": "inverse",
            "device": device,
            "W_true": W_true,
            "R": R,
            "excluded_readings": results["excluded_readings"],
        },
    )
    save_checkpoint(checkpoint, os.path.join(CHECKPOINT_DIR, "inverse_model.pt"))


def train_plate(device: str) -> None:
    """Train the plate response PINN model.

    Generates training data for a simply-supported plate under blast loading,
    builds the PlatePINN, trains with PINNTrainer, and saves checkpoint.

    Args:
        device: Compute device ('cuda' or 'cpu').
    """
    print("\n=== Training Plate PINN ===")

    # Plate parameters: steel plate 1m x 1m x 10mm
    plate_params = PlateParameters(
        a=1.0, b_dim=1.0, h=0.01,
        E=200e9, rho=7850.0, nu=0.3,
    )

    # Blast parameters for pressure loading
    W, R, b = 10.0, 5.0, 1.5
    kb_model = KingeryBulmashModel()
    Z = R / (W ** (1.0 / 3.0))
    kb_params = kb_model.compute_blast_params(Z)
    blast_params = BlastParameters(
        W=W, R=R, Z=Z,
        P_so=kb_params.P_so,
        t_plus=kb_params.t_plus,
        b=b,
        impulse=kb_params.impulse,
    )

    print(f"  Plate: {plate_params.a}m x {plate_params.b_dim}m x {plate_params.h*1000:.0f}mm steel")
    print(f"  Loading: P_so={blast_params.P_so:.0f}Pa, t+={blast_params.t_plus*1000:.2f}ms")

    # Define pressure field callable for the plate PINN
    P_so = blast_params.P_so
    t_plus = blast_params.t_plus
    b_decay = blast_params.b

    def pressure_field(x):
        """Uniform Friedlander pressure loading over the plate surface.

        Args:
            x: Input array/tensor of shape (N, 3) with columns [x, y, t].

        Returns:
            Pressure values of shape (N, 1).
        """
        if isinstance(x, torch.Tensor):
            t = x[:, 2:3]
            tau = t / t_plus
            P = P_so * (1.0 - tau) * torch.exp(-b_decay * tau)
            P = torch.where(t <= t_plus, P, torch.zeros_like(P))
            return P
        else:
            t = x[:, 2:3]
            tau = t / t_plus
            P = P_so * (1.0 - tau) * np.exp(-b_decay * tau)
            P = np.where(t <= t_plus, P, 0.0)
            return P

    # Build plate PINN and train (suppress DeepXDE verbose output)
    plate_pinn = PlatePINN(device=device)
    plate_pinn.set_time_end(2.0 * t_plus)
    config = TrainingConfig(max_iterations=10000, learning_rate=1e-3)
    trainer = PINNTrainer(config=config, log_dir="./logs/plate")

    with suppress_deepxde():
        model = plate_pinn.build_model(plate_params, pressure_field)
        result = trainer.train(model)

    print(f"  Training complete: converged={result['converged']}, "
          f"final_iter={result['final_iteration']}")

    # Save checkpoint
    checkpoint = ModelCheckpoint(
        model_state_dict=model.net.state_dict(),
        optimizer_state_dict=None,
        training_config=config,
        loss_history=result["loss_history"],
        convergence_iteration=result.get("convergence_iteration"),
        blast_params=blast_params,
        plate_params=plate_params,
        trainable_params=None,
        metadata={
            "timestamp": datetime.now().isoformat(),
            "mode": "plate",
            "device": device,
            "converged": result["converged"],
            "final_iteration": result["final_iteration"],
        },
    )
    save_checkpoint(checkpoint, os.path.join(CHECKPOINT_DIR, "plate_model.pt"))


def main() -> None:
    """Main entry point: parse args and dispatch training."""
    args = parse_args()
    device = resolve_device(args.device)

    print(f"[INFO] Training mode: {args.mode}")
    print(f"[INFO] Device: {device}")

    if args.mode == "forward":
        train_forward(device)
    elif args.mode == "inverse":
        train_inverse(device)
    elif args.mode == "plate":
        train_plate(device)
    elif args.mode == "all":
        train_forward(device)
        train_inverse(device)
        train_plate(device)

    print("\n[INFO] Training complete.")


if __name__ == "__main__":
    main()
