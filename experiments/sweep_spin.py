import csv

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from research_utils import (
    RESULTS_DIR,
    save_figure,
    simulate_default_stone,
    total_rotations,
)


INITIAL_SPEED = 2.4
ASYMMETRY_BETA = 0.9
INITIAL_SPINS = np.linspace(0.0, 3.0, 7)


def main():
    rows = []
    for omega in INITIAL_SPINS:
        trajectory = simulate_default_stone(
            speed=INITIAL_SPEED,
            omega=float(omega),
            params=SimulationParams(beta=ASYMMETRY_BETA, gamma=0.3),
        )
        rows.append({
            "initial_omega_rad_s": float(omega),
            "beta": ASYMMETRY_BETA,
            "initial_speed_m_s": INITIAL_SPEED,
            "final_x_m": float(trajectory.x[-1]),
            "final_y_m": float(trajectory.y[-1]),
            "lateral_displacement_m": float(trajectory.lateral_displacement[-1]),
            "total_rotations": total_rotations(trajectory),
            "duration_s": float(trajectory.time[-1]),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "sweep_spin.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [row["total_rotations"] for row in rows],
        [row["lateral_displacement_m"] for row in rows],
        marker="o",
    )
    axis.axvspan(2, 4, color="green", alpha=0.15, label="2–4 оборота")
    axis.set_xlabel("Число оборотов во время скольжения")
    axis.set_ylabel("Боковое смещение [м]")
    axis.set_title(f"Смещение при разных оборотах (β={ASYMMETRY_BETA:g})")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure_path = save_figure(figure, "sweep_spin.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"начальное вращение={row['initial_omega_rad_s']:.2f} рад/с, "
            f"обороты={row['total_rotations']:.3f}, "
            f"смещение={row['lateral_displacement_m']:.4f} м"
        )


if __name__ == "__main__":
    main()