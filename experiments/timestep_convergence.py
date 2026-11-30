import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
import simulation.single_stone as single_stone
from numerics.quadrature import integrate_gauss_legendre
from research_utils import RESULTS_DIR, save_figure


INITIAL_STATE = np.array([0.0, 0.0, 2.2, 0.0, 1.0])
QUADRATURE_COUNTS = [8, 16, 32, 64]
INTEGRATOR_TOLERANCES = [1e-3, 1e-4, 1e-5]
REFERENCE_QUADRATURE_COUNT = 128
REFERENCE_TOLERANCE = 1e-7


def _simulate(quadrature_count, tolerance, count_evaluations=False):
    params = SimulationParams(beta=0.1, gamma=0.3, u_s=1e-3)
    original_derivatives = single_stone.derivatives
    evaluation_count = 0

    def counted_derivatives(*args, **kwargs):
        nonlocal evaluation_count
        evaluation_count += 1
        return original_derivatives(*args, **kwargs)

    if count_evaluations:
        single_stone.derivatives = counted_derivatives

    started = time.perf_counter()
    try:
        trajectory = single_stone.simulate_single_stone(
            initial_state=INITIAL_STATE,
            params=params,
            quadrature_method=integrate_gauss_legendre,
            n_steps=quadrature_count,
            step_init=0.01,
            max_time=40.0,
            velocity_tolerance=1e-3,
            omega_tolerance=1e-3,
            tol=tolerance,
        )
    finally:
        single_stone.derivatives = original_derivatives

    return trajectory, evaluation_count, time.perf_counter() - started


def main():
    reference, _, _ = _simulate(
        REFERENCE_QUADRATURE_COUNT, REFERENCE_TOLERANCE
    )
    rows = []

    for quadrature_count in QUADRATURE_COUNTS:
        for tolerance in INTEGRATOR_TOLERANCES:
            trajectory, evaluations, elapsed = _simulate(
                quadrature_count,
                tolerance,
                count_evaluations=True,
            )
            final_position_error = float(np.linalg.norm(
                trajectory.final_position - reference.final_position
            ))
            rows.append({
                "quadrature_nodes": quadrature_count,
                "integrator_tolerance": tolerance,
                "final_position_error_m": final_position_error,
                "rhs_evaluations": evaluations,
                "runtime_seconds": elapsed,
                "reference_nodes": REFERENCE_QUADRATURE_COUNT,
                "reference_tolerance": REFERENCE_TOLERANCE,
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "timestep_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for tolerance in INTEGRATOR_TOLERANCES:
        selected = [
            row for row in rows
            if row["integrator_tolerance"] == tolerance
        ]
        axes[0].loglog(
            [row["rhs_evaluations"] for row in selected],
            [row["final_position_error_m"] for row in selected],
            marker="o",
            label=f"tol={tolerance:g}",
        )
    axes[0].set_xlabel("Right-hand-side evaluations")
    axes[0].set_ylabel("Final-position error [m]")
    axes[0].set_title("Accuracy versus computational work")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    for quadrature_count in QUADRATURE_COUNTS:
        selected = [
            row for row in rows
            if row["quadrature_nodes"] == quadrature_count
        ]
        axes[1].loglog(
            [row["runtime_seconds"] for row in selected],
            [row["final_position_error_m"] for row in selected],
            marker="o",
            label=f"nodes={quadrature_count}",
        )
    axes[1].set_xlabel("Runtime [s]")
    axes[1].set_ylabel("Final-position error [m]")
    axes[1].set_title("Accuracy versus wall-clock time")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    figure.suptitle("Quadrature and adaptive RK4 error-cost balance")
    figure.tight_layout()
    figure_path = save_figure(figure, "timestep_convergence.png")
    print(f"Reference final position: {reference.final_position}")
    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"nodes={row['quadrature_nodes']:>3}, "
            f"tol={row['integrator_tolerance']:.0e}, "
            f"error={row['final_position_error_m']:.4g} m, "
            f"RHS={row['rhs_evaluations']}, "
            f"time={row['runtime_seconds']:.3f} s"
        )


if __name__ == "__main__":
    main()