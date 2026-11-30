import csv
import time

import matplotlib.pyplot as plt
import numpy as np

import simulation.multi_stone as multi_stone
from config import SimulationParams
from numerics.quadrature import integrate_gauss_legendre
from numerics.shooting import broyden_method, newton_method, shoot_to_target
from research_utils import RESULTS_DIR, save_figure


METHODS = {
    "Newton (finite-difference Jacobian)": newton_method,
    "Broyden (rank-one Jacobian updates)": broyden_method,
}


def _run_method(label, root_solver):
    original_simulator = multi_stone.simulate_multiple_stones
    simulation_count = 0

    def counted_simulator(*args, **kwargs):
        nonlocal simulation_count
        simulation_count += 1
        return original_simulator(*args, **kwargs)

    multi_stone.simulate_multiple_stones = counted_simulator
    started = time.perf_counter()
    try:
        solution = shoot_to_target(
            start_position=[0.0, 0.0],
            target_position=[0.70, 0.0],
            params=SimulationParams(
                mu0=0.5,
                beta=0.0,
                gamma=0.0,
                u_s=1e-2,
            ),
            quadrature_method=integrate_gauss_legendre,
            launch_guess=[1.9, 0.0],
            obstacle_positions=[[0.5, 0.0]],
            target_stone_index=0,
            n_steps=4,
            collision_step=0.01,
            max_time=3.0,
            velocity_tolerance=0.02,
            omega_tolerance=0.02,
            position_tolerance=0.01,
            max_iter=15,
            collision_restitution=0.2,
            collision_friction=0.0,
            root_solver=root_solver,
        )
        return {
            "method": label,
            "success": True,
            "speed_m_s": solution.speed,
            "angle_rad": solution.angle,
            "position_error_m": solution.position_error,
            "simulation_evaluations": simulation_count,
            "collision_count": len(solution.collision_events),
            "runtime_seconds": time.perf_counter() - started,
            "failure": "",
        }
    except RuntimeError as error:
        return {
            "method": label,
            "success": False,
            "speed_m_s": "",
            "angle_rad": "",
            "position_error_m": "",
            "simulation_evaluations": simulation_count,
            "collision_count": "",
            "runtime_seconds": time.perf_counter() - started,
            "failure": str(error),
        }
    finally:
        multi_stone.simulate_multiple_stones = original_simulator


def main():
    rows = [
        _run_method(label, method)
        for label, method in METHODS.items()
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "shooting_method_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    successful = [row for row in rows if row["success"]]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = [row["method"].split(" ")[0] for row in rows]
    axes[0].bar(
        labels,
        [
            float(row["position_error_m"])
            if row["success"] else np.nan
            for row in rows
        ],
    )
    axes[0].set_ylabel("Target position error [m]")
    axes[0].set_title("Convergence accuracy")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(
        labels,
        [row["simulation_evaluations"] for row in rows],
    )
    axes[1].set_ylabel("Full collision-aware simulations")
    axes[1].set_title("Objective evaluation cost")
    axes[1].grid(True, axis="y", alpha=0.3)
    figure.suptitle("Newton versus Broyden for a take-out behind a guard")
    figure.tight_layout()
    figure_path = save_figure(figure, "shooting_method_comparison.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    print("Scenario: target stone starts at x=0.5 m; target is x=0.7 m.")
    for row in rows:
        if row["success"]:
            print(
                f"{row['method']}: speed={row['speed_m_s']:.5f} m/s, "
                f"angle={row['angle_rad']:.5g} rad, "
                f"error={row['position_error_m']:.5g} m, "
                f"simulations={row['simulation_evaluations']}, "
                f"time={row['runtime_seconds']:.2f} s"
            )
        else:
            print(
                f"{row['method']}: failed after "
                f"{row['simulation_evaluations']} simulations: {row['failure']}"
            )
    if not successful:
        raise RuntimeError("Both shooting methods failed for the comparison case")


if __name__ == "__main__":
    main()
