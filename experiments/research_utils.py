from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from numerics.quadrature import integrate_gauss_legendre
from simulation.single_stone import simulate_single_stone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "research"


def prepare_figure(title, xlabel, ylabel):
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig, axis


def save_figure(fig, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def simulate_default_stone(
    speed=2.4,
    omega=1.5,
    params=None,
    quadrature_nodes=12,
    integrator_tolerance=1e-3,
    velocity_tolerance=1e-3,
    omega_tolerance=1e-3,
):
    if params is None:
        params = SimulationParams()
    initial_state = np.array([0.0, 0.0, speed, 0.0, omega])
    return simulate_single_stone(
        initial_state=initial_state,
        params=params,
        quadrature_method=integrate_gauss_legendre,
        n_steps=quadrature_nodes,
        step_init=0.01,
        max_time=40.0,
        velocity_tolerance=velocity_tolerance,
        omega_tolerance=omega_tolerance,
        tol=integrator_tolerance,
    )


def total_rotations(trajectory):
    angle = np.trapezoid(trajectory.omega, trajectory.time)
    return float(abs(angle) / (2 * np.pi))
