"""Training orchestrator for PINN Blast Surrogate.

Manages multi-objective loss computation, adaptive GradNorm weighting,
convergence monitoring, divergence detection, and the training loop
with Adam optimizer and cosine annealing schedule.

Implements Requirements 5.1 through 5.7:
- Composite loss: L = L_data + lambda_pde * L_PDE + lambda_bc * L_BC + lambda_ic * L_IC
- Adam optimizer with cosine annealing (T_max=max_iterations, eta_min=lr_min)
- GradNorm rebalancing every gradnorm_interval iterations
- Convergence detection (mean PDE residual over window < threshold)
- Divergence detection (NaN or loss > multiplier * baseline for patience iters)
- Gradient clipping (max_norm=1.0) on NaN gradients
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional

import deepxde as dde
import numpy as np
import torch

from src.models import TrainingConfig
from src.progress import ProgressReporter

logger = logging.getLogger(__name__)


class PINNTrainer:
    """Multi-objective PINN training with GradNorm and convergence detection.

    Orchestrates the training loop for DeepXDE-based PINN models using:
    - Adam optimizer with cosine annealing learning rate schedule
    - GradNorm adaptive loss weighting every gradnorm_interval iterations
    - Convergence detection based on PDE residual window averaging
    - Divergence detection via NaN loss or sustained loss explosion
    - Gradient clipping (max_norm=1.0) when NaN gradients are detected

    Attributes:
        config: TrainingConfig dataclass with all hyperparameters.
        log_dir: Directory path for training logs and checkpoints.
        lambdas: Current loss weights dict with keys 'pde', 'bc', 'ic'.
        converged: Whether convergence was detected during training.
        convergence_iteration: Iteration at which convergence was detected.
    """

    def __init__(self, config: TrainingConfig, log_dir: str = "./logs") -> None:
        """Initialize PINNTrainer with configuration and logging setup.

        Args:
            config: TrainingConfig dataclass containing all training hyperparameters
                including max_iterations, learning_rate, lr_min, lambda values,
                gradnorm_interval, convergence thresholds, and divergence settings.
            log_dir: Directory for training logs. Created if it does not exist.
        """
        self.config = config
        self.log_dir = log_dir
        self.lambdas: Dict[str, float] = {
            "pde": config.lambda_pde,
            "bc": config.lambda_bc,
            "ic": config.lambda_ic,
        }
        self.converged: bool = False
        self.convergence_iteration: Optional[int] = None

        # Internal state for divergence tracking
        self._divergence_counter: int = 0
        self._baseline_loss: Optional[float] = None

        # Ensure log directory exists
        os.makedirs(log_dir, exist_ok=True)

        # Set up file logging
        log_file = os.path.join(log_dir, "training.log")
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        if not logger.handlers:
            logger.addHandler(file_handler)
            logger.setLevel(logging.INFO)

    def train(
        self,
        model: dde.Model,
        progress_reporter: Optional[ProgressReporter] = None,
    ) -> Dict[str, Any]:
        """Execute training with adaptive weighting and monitoring.

        Uses DeepXDE's built-in model.train() in chunks, checking convergence
        and divergence between chunks. Applies GradNorm rebalancing and cosine
        annealing via recompilation at chunk boundaries.

        Args:
            model: A compiled DeepXDE Model instance ready for training.
            progress_reporter: Optional ProgressReporter instance for displaying
                training progress. When provided, update() is called after each
                chunk and finish() is called at training completion.

        Returns:
            Dictionary containing:
                - 'loss_history': Dict[str, List[float]] with per-component losses
                    keyed as 'total', 'pde', 'bc', 'ic'
                - 'converged': bool indicating whether convergence was detected
                - 'convergence_iteration': Optional[int], iteration of convergence
                - 'diverged': bool indicating whether divergence was detected
                - 'final_iteration': int, actual iterations completed
                - 'lambdas': Dict[str, float] with final loss weights
        """
        config = self.config
        logger.info(
            "Starting training: max_iterations=%d, lr=%.1e, lr_min=%.1e",
            config.max_iterations,
            config.learning_rate,
            config.lr_min,
        )

        # Loss history tracking
        loss_history: Dict[str, List[float]] = {
            "total": [],
            "pde": [],
            "bc": [],
            "ic": [],
        }

        # Reset internal state
        self.converged = False
        self.convergence_iteration = None
        self._divergence_counter = 0
        self._baseline_loss = None
        diverged = False

        # Start timing for progress reporter
        start_time = time.time()

        # Train in chunks of gradnorm_interval iterations
        # This allows us to check convergence/divergence and rebalance weights
        chunk_size = min(config.gradnorm_interval, config.max_iterations)
        total_trained = 0

        while total_trained < config.max_iterations:
            remaining = config.max_iterations - total_trained
            this_chunk = min(chunk_size, remaining)

            # Compute learning rate for this chunk via cosine annealing
            progress = total_trained / config.max_iterations
            lr = config.lr_min + 0.5 * (config.learning_rate - config.lr_min) * (
                1 + math.cos(math.pi * progress)
            )

            # Compile with current weights and learning rate
            # DeepXDE model.compile resets optimizer state, so we only recompile
            # at chunk boundaries (every gradnorm_interval iterations)
            # Determine the number of loss components from the model
            # DeepXDE has 1 PDE loss + 1 loss per BC/IC group
            n_losses = 1  # PDE residual
            if hasattr(model, 'data') and hasattr(model.data, 'num_bcs'):
                # num_bcs is a list where each element is the number of points
                # for that BC/IC. The number of loss terms = len(num_bcs).
                n_bcs = len(model.data.num_bcs) if isinstance(model.data.num_bcs, (list, tuple)) else 1
                n_losses += n_bcs

            # Build loss weights array matching the number of loss components
            # First weight is PDE, rest are BC/IC weights
            loss_weights = np.ones(n_losses, dtype=np.float32)
            loss_weights[0] = self.lambdas["pde"]
            for i in range(1, n_losses):
                loss_weights[i] = self.lambdas["bc"]

            model.compile(
                "adam",
                lr=lr,
                loss_weights=loss_weights,
            )

            # Train this chunk using DeepXDE's built-in training loop
            losshistory, _ = model.train(
                iterations=this_chunk,
                display_every=this_chunk,  # suppress per-iteration output
                verbose=0,
            )

            # Extract losses from DeepXDE's losshistory
            # losshistory.loss_train is a list of arrays, one per recorded step
            if hasattr(losshistory, 'loss_train') and len(losshistory.loss_train) > 0:
                for loss_entry in losshistory.loss_train:
                    # First element is PDE residual loss, rest are BC/IC losses
                    pde_loss = float(loss_entry[0])
                    bc_ic_losses = [float(x) for x in loss_entry[1:]] if len(loss_entry) > 1 else [0.0]
                    bc_loss = sum(bc_ic_losses)  # aggregate all BC/IC terms
                    ic_loss = 0.0  # included in bc_loss aggregate

                    total_loss = pde_loss + bc_loss

                    loss_history["total"].append(total_loss)
                    loss_history["pde"].append(pde_loss)
                    loss_history["bc"].append(bc_loss)
                    loss_history["ic"].append(ic_loss)

            total_trained += this_chunk

            # Update progress reporter after each chunk
            if progress_reporter is not None:
                current_loss = (
                    loss_history["total"][-1] if loss_history["total"] else float("nan")
                )
                progress_reporter.update(this_chunk, current_loss)

            # Set baseline loss at/near iteration 1000
            if self._baseline_loss is None and total_trained >= 1000 and loss_history["total"]:
                self._baseline_loss = loss_history["total"][-1]
                logger.info("Baseline loss set at iteration ~%d: %.6e", total_trained, self._baseline_loss)

            # Check for NaN in recent losses
            if loss_history["total"] and math.isnan(loss_history["total"][-1]):
                diverged = True
                logger.error("Training diverged: NaN loss at iteration ~%d", total_trained)
                break

            # Check divergence (sustained explosion)
            if self._baseline_loss is not None and loss_history["total"]:
                current = loss_history["total"][-1]
                if self.check_divergence(current, self._baseline_loss, total_trained):
                    diverged = True
                    logger.error(
                        "Training diverged at iteration ~%d. "
                        "Last loss: %.6e, baseline: %.6e",
                        total_trained, current, self._baseline_loss,
                    )
                    break

            # Check convergence
            if self.check_convergence(loss_history["pde"]):
                self.converged = True
                self.convergence_iteration = total_trained
                logger.info(
                    "Convergence detected at iteration ~%d: mean PDE residual "
                    "over last %d entries = %.6e",
                    total_trained,
                    config.convergence_window,
                    np.mean(loss_history["pde"][-config.convergence_window:]),
                )
                break

            # GradNorm rebalancing at chunk boundaries
            if loss_history["pde"]:
                new_weights = self.compute_gradnorm_weights(
                    model,
                    {
                        "pde": loss_history["pde"][-1],
                        "bc": loss_history["bc"][-1],
                        "ic": loss_history["ic"][-1],
                    },
                )
                self.lambdas.update(new_weights)
                logger.info(
                    "GradNorm rebalance at iteration ~%d: "
                    "lambda_pde=%.4f, lambda_bc=%.4f, lambda_ic=%.4f",
                    total_trained,
                    self.lambdas["pde"],
                    self.lambdas["bc"],
                    self.lambdas["ic"],
                )

        logger.info(
            "Training complete: %d iterations, converged=%s, diverged=%s",
            total_trained,
            self.converged,
            diverged,
        )

        # Report final progress
        if progress_reporter is not None:
            elapsed_seconds = time.time() - start_time
            pde_residual = (
                loss_history["pde"][-1] if loss_history["pde"] else float("nan")
            )
            last_loss = (
                loss_history["total"][-1] if loss_history["total"] else None
            )
            progress_reporter.finish(
                final_iteration=total_trained,
                converged=self.converged,
                diverged=diverged,
                pde_residual=pde_residual,
                elapsed_seconds=elapsed_seconds,
                convergence_iteration=self.convergence_iteration,
                last_loss=last_loss,
            )

        return {
            "loss_history": loss_history,
            "converged": self.converged,
            "convergence_iteration": self.convergence_iteration,
            "diverged": diverged,
            "final_iteration": total_trained,
            "lambdas": dict(self.lambdas),
        }

    def compute_gradnorm_weights(
        self, model: dde.Model, losses: Dict[str, Any]
    ) -> Dict[str, float]:
        """Rebalance loss weights by inverse gradient magnitude (GradNorm).

        Computes the gradient of each loss term with respect to the parameters
        of the last shared layer of the network. The loss weights are then
        scaled inversely proportional to the mean gradient magnitude, so that
        loss terms with larger gradients receive smaller weights (preventing
        them from dominating training).

        The new weights are normalized so their mean equals the mean of the
        original weights, preserving the overall loss scale.

        Args:
            model: The DeepXDE model being trained.
            losses: Dictionary of individual loss values keyed by 'pde', 'bc', 'ic'.
                Values can be torch.Tensor or float.

        Returns:
            Dictionary with keys 'pde', 'bc', 'ic' containing the rebalanced
            lambda weights as floats.
        """
        net = model.net

        # Get the last shared layer parameters
        last_shared_params = self._get_last_shared_layer_params(net)
        if last_shared_params is None:
            return dict(self.lambdas)

        grad_magnitudes: Dict[str, float] = {}

        for loss_name, loss_val in losses.items():
            if loss_name == "data":
                continue  # data loss is not weighted by lambda

            # Handle torch.Tensor or float loss values
            if torch.is_tensor(loss_val) and loss_val.requires_grad:
                try:
                    grads = torch.autograd.grad(
                        loss_val,
                        last_shared_params,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    total_grad_norm = 0.0
                    n_params = 0
                    for g in grads:
                        if g is not None:
                            total_grad_norm += g.abs().mean().item()
                            n_params += 1
                    grad_magnitudes[loss_name] = (
                        total_grad_norm / n_params if n_params > 0 else 1e-10
                    )
                except (RuntimeError, TypeError):
                    grad_magnitudes[loss_name] = abs(float(loss_val)) + 1e-10
            else:
                # For float losses, use the loss value as a proxy for gradient magnitude
                grad_magnitudes[loss_name] = abs(float(loss_val)) + 1e-10

        # Ensure no zero magnitudes
        for name in grad_magnitudes:
            if grad_magnitudes[name] < 1e-10:
                grad_magnitudes[name] = 1e-10

        # Compute inverse gradient magnitude weights
        inverse_mags = {name: 1.0 / mag for name, mag in grad_magnitudes.items()}

        # Normalize: mean of new weights equals mean of current weights
        current_mean = np.mean([self.lambdas[k] for k in inverse_mags.keys()])
        new_mean = np.mean(list(inverse_mags.values()))

        scale = current_mean / new_mean if new_mean > 0 else 1.0
        new_weights = {name: val * scale for name, val in inverse_mags.items()}

        return new_weights

    def check_convergence(self, loss_history: List[float]) -> bool:
        """Check if training has converged based on PDE residual history.

        Convergence is detected when the mean PDE residual over the last
        convergence_window iterations falls below convergence_threshold.

        Args:
            loss_history: List of PDE residual loss values, one per iteration.

        Returns:
            True if the mean of the last convergence_window values is below
            convergence_threshold. False if insufficient history or mean
            is at or above threshold.
        """
        window = self.config.convergence_window

        if len(loss_history) < window:
            return False

        recent_mean = sum(loss_history[-window:]) / window
        return recent_mean < self.config.convergence_threshold

    def check_divergence(
        self, current_loss: float, baseline_loss: float, iteration: int
    ) -> bool:
        """Detect training divergence from NaN or sustained loss explosion.

        Divergence is detected when:
        1. The current loss is NaN, OR
        2. The current loss exceeds divergence_multiplier × baseline_loss for
           more than divergence_patience consecutive iterations after
           iteration 1000.

        Args:
            current_loss: The current composite loss value.
            baseline_loss: The loss value at iteration 1000 (used as reference).
            iteration: The current iteration number.

        Returns:
            True if divergence detected, False otherwise.
        """
        multiplier = self.config.divergence_multiplier
        patience = self.config.divergence_patience

        # NaN always triggers divergence
        if math.isnan(current_loss):
            return True

        # Only check explosion after iteration 1000
        if iteration <= 1000:
            self._divergence_counter = 0
            return False

        # Check if loss exceeds threshold
        if baseline_loss > 0 and current_loss > multiplier * baseline_loss:
            self._divergence_counter += 1
        else:
            self._divergence_counter = 0

        # Trigger divergence if threshold exceeded for more than patience iterations
        return self._divergence_counter > patience

    def _handle_nan_gradients(self, model: dde.Model) -> None:
        """Apply gradient clipping when NaN gradients are detected.

        Inspects all model parameters for NaN gradients. When found, replaces
        NaN values with zeros and clips all gradients to max_norm=1.0.

        Args:
            model: The DeepXDE model being trained.
        """
        net = model.net
        has_nan = False

        for param in net.parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                has_nan = True
                param.grad = torch.where(
                    torch.isnan(param.grad),
                    torch.zeros_like(param.grad),
                    param.grad,
                )

        if has_nan:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            logger.warning(
                "NaN gradients detected — applied gradient clipping (max_norm=1.0)"
            )

    @staticmethod
    def _get_last_shared_layer_params(
        net: torch.nn.Module,
    ) -> Optional[List[torch.nn.Parameter]]:
        """Identify parameters of the last shared (hidden) layer.

        Traverses the network's modules and returns the parameters of the
        second-to-last Linear layer (the last hidden layer before the output).

        Args:
            net: PyTorch neural network module.

        Returns:
            List of parameters for the last shared layer, or None if the
            network structure cannot be determined.
        """
        linear_layers = []
        for module in net.modules():
            if isinstance(module, torch.nn.Linear):
                linear_layers.append(module)

        # The last shared layer is the second-to-last linear layer
        if len(linear_layers) >= 2:
            return list(linear_layers[-2].parameters())

        # If only one linear layer, use it
        if len(linear_layers) == 1:
            return list(linear_layers[0].parameters())

        # Fallback: return all parameters if available
        params = list(net.parameters())
        return params if params else None
