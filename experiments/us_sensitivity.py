import csv

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from research_utils import RESULTS_DIR, save_figure, simulate_default_stone


REGULARIZATIONS = [1e-2, 1e-3, 1e-4]
STOP_TOLERANCES = [1e-2, 1e-3, 1e-4]


def main():
    rows = []
    for u_s in REGULARIZATIONS:
        for stop_tolerance in STOP_TOLERANCES:
            params = SimulationParams(
                beta=0.2,
                gamma=0.3,
                u_s=u_s,
                stop_velocity=stop_tolerance,
            )
            trajectory = simulate_default_stone(
                speed=2.4,
                omega=1.5,
                params=params,
                quadrature_nodes=16,
                integrator_tolerance=1e-4,
                velocity_tolerance=stop_tolerance,
                omega_tolerance=stop_tolerance,
            )
            rows.append({
                "u_s_m_s": u_s,
                "stop_velocity_tolerance_m_s": stop_tolerance,
                "final_x_m": float(trajectory.x[-1]),
                "final_y_m": float(trajectory.y[-1]),
                "final_speed_m_s": float(trajectory.speed[-1]),
                "final_omega_rad_s": float(trajectory.omega[-1]),
                "duration_s": float(trajectory.time[-1]),
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "us_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for stop_tolerance in STOP_TOLERANCES:
        selected = [
            row for row in rows
            if row["stop_velocity_tolerance_m_s"] == stop_tolerance
        ]
        axes[0].semilogx(
            [row["u_s_m_s"] for row in selected],
            [row["final_x_m"] for row in selected],
            marker="o",
            label=f"stop tolerance={stop_tolerance:g}",
        )
        axes[1].semilogx(
            [row["u_s_m_s"] for row in selected],
            [row["duration_s"] for row in selected],
            marker="o",
            label=f"stop tolerance={stop_tolerance:g}",
        )
    axes[0].set_xlabel("Regularization u_s [m/s]")
    axes[0].set_ylabel("Final x [m]")
    axes[0].set_title("Endpoint sensitivity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Regularization u_s [m/s]")
    axes[1].set_ylabel("Stopping time [s]")
    axes[1].set_title("Stopping-time sensitivity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.suptitle("Regularization and stopping-threshold sensitivity")
    figure.tight_layout()
    figure_path = save_figure(figure, "us_sensitivity.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"u_s={row['u_s_m_s']:.0e}, "
            f"stop_tol={row['stop_velocity_tolerance_m_s']:.0e}, "
            f"x={row['final_x_m']:.6f} m, "
            f"y={row['final_y_m']:.6f} m, "
            f"duration={row['duration_s']:.4f} s"
        )


if __name__ == "__main__":
    main()
