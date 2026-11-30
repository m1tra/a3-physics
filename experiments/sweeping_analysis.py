import csv

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from research_utils import RESULTS_DIR, save_figure, simulate_default_stone


INITIAL_SPEED = 2.6
INITIAL_OMEGA = 1.5
SWEEP_REDUCTION = 0.2
SWEEP_SEGMENTS = {
    "none": (100.0, 101.0),
    "early": (2.0, 9.0),
    "late": (20.0, 27.0),
}


def main():
    rows = []
    trajectories = {}
    for label, (sweep_start, sweep_end) in SWEEP_SEGMENTS.items():
        params = SimulationParams(
            beta=0.2,
            gamma=0.3,
            sweep_start=sweep_start,
            sweep_end=sweep_end,
            sweep_reduction=SWEEP_REDUCTION,
        )
        trajectory = simulate_default_stone(
            speed=INITIAL_SPEED,
            omega=INITIAL_OMEGA,
            params=params,
        )
        trajectories[label] = trajectory
        rows.append({
            "sweep_case": label,
            "sweep_start_m": sweep_start,
            "sweep_end_m": sweep_end,
            "sweep_reduction": SWEEP_REDUCTION if label != "none" else 0.0,
            "final_x_m": float(trajectory.x[-1]),
            "final_y_m": float(trajectory.y[-1]),
            "lateral_displacement_m": float(trajectory.lateral_displacement[-1]),
            "duration_s": float(trajectory.time[-1]),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "sweeping_analysis.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, trajectory in trajectories.items():
        axes[0].plot(
            trajectory.x,
            trajectory.y,
            label=label,
        )
        axes[1].plot(
            np.hypot(trajectory.x, trajectory.y),
            trajectory.speed,
            label=label,
        )
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Trajectories with early and late sweeping")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Distance from release [m]")
    axes[1].set_ylabel("Speed [m/s]")
    axes[1].set_title("Speed along the sheet")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.suptitle("Sweeping timing comparison")
    figure.tight_layout()
    figure_path = save_figure(figure, "sweeping_analysis.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"{row['sweep_case']}: end=({row['final_x_m']:.3f}, "
            f"{row['final_y_m']:.3f}) m, duration={row['duration_s']:.3f} s"
        )


if __name__ == "__main__":
    main()