import csv

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from research_utils import RESULTS_DIR, save_figure, simulate_default_stone


BETA_VALUES = np.linspace(0.0, 0.99, 11)
TARGET_LATERAL_DISPLACEMENT = 1.25
INITIAL_SPEED = 2.4
INITIAL_OMEGA = 3.0


def main():
    rows = []
    for beta in BETA_VALUES:
        params = SimulationParams(beta=float(beta), gamma=0.3)
        trajectory = simulate_default_stone(
            speed=INITIAL_SPEED,
            omega=INITIAL_OMEGA,
            params=params,
        )
        rows.append({
            "beta": float(beta),
            "initial_speed_m_s": INITIAL_SPEED,
            "initial_omega_rad_s": INITIAL_OMEGA,
            "final_x_m": float(trajectory.x[-1]),
            "final_y_m": float(trajectory.y[-1]),
            "lateral_displacement_m": float(trajectory.lateral_displacement[-1]),
            "duration_s": float(trajectory.time[-1]),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "sweep_beta.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [row["beta"] for row in rows],
        [row["lateral_displacement_m"] for row in rows],
        marker="o",
    )
    axis.axhspan(1.0, 1.5, color="green", alpha=0.15, label="Ориентир: 1–1,5 м")
    axis.axhline(TARGET_LATERAL_DISPLACEMENT, color="green", linestyle="--")
    axis.set_xlabel("Параметр асимметрии β")
    axis.set_ylabel("Боковое смещение [м]")
    axis.set_title(
        f"Смещение при разных β (v₀={INITIAL_SPEED:g} м/с, "
        f"ω₀={INITIAL_OMEGA:g} рад/с)"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure_path = save_figure(figure, "sweep_beta.png")

    best = min(
        rows,
        key=lambda row: abs(
            row["lateral_displacement_m"] - TARGET_LATERAL_DISPLACEMENT
        ),
    )
    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    print(
        f"Closest sampled beta={best['beta']:.3f}: "
        f"lateral displacement={best['lateral_displacement_m']:.4f} m"
    )
    if not 1.0 <= best["lateral_displacement_m"] <= 1.5:
        print("Selected beta values did not reach the 1.0-1.5 m target range.")


if __name__ == "__main__":
    main()