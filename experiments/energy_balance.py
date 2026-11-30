import csv

import matplotlib.pyplot as plt
import numpy as np

from analysis.energy import friction_power, kinetic_energy
from config import SimulationParams
from numerics.integrator import rk4_step
from numerics.quadrature import integrate_gauss_legendre, integrate_simpson
from research_utils import RESULTS_DIR, save_figure
from simulation.single_stone import derivatives


INITIAL_STATE = np.array([0.0, 0.0, 2.2, 0.1, 2.0])
FINAL_TIME = 2.0
STEP_SIZES = [0.5, 0.25, 0.125, 0.0625]
QUADRATURE_NODES = 32
ENERGY_TOLERANCE = 1e-6


def _measure(step_size, params):
    step_count = round(FINAL_TIME / step_size)
    if step_count % 2:
        raise ValueError("Composite Simpson integration requires an even step count")

    derivative = lambda state: derivatives(
        state,
        params,
        integrate_gauss_legendre,
        QUADRATURE_NODES,
    )
    states = [INITIAL_STATE.copy()]
    for _ in range(step_count):
        states.append(rk4_step(derivative, states[-1], step_size))

    powers = [
        friction_power(state, params, integrate_gauss_legendre, QUADRATURE_NODES)
        for state in states
    ]
    work = integrate_simpson(
        lambda time: powers[int(round(time / step_size))],
        0.0,
        FINAL_TIME,
        step_count,
    )
    energy_change = kinetic_energy(states[-1], params) - kinetic_energy(
        states[0], params
    )
    scale = max(kinetic_energy(states[0], params), abs(work))
    relative_error = abs(energy_change - work) / scale
    return {
        "step_size_s": step_size,
        "kinetic_energy_change_j": energy_change,
        "friction_work_j": work,
        "energy_balance_error_j": energy_change - work,
        "normalized_energy_balance_error": relative_error,
        "tolerance": ENERGY_TOLERANCE,
        "quadrature_nodes": QUADRATURE_NODES,
    }


def main():
    params = SimulationParams(beta=0.2, gamma=0.3, u_s=1e-3)
    rows = [_measure(step_size, params) for step_size in STEP_SIZES]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "energy_balance.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.loglog(
        [row["step_size_s"] for row in rows],
        [row["normalized_energy_balance_error"] for row in rows],
        marker="o",
        linewidth=2,
        label="Нормированная невязка",
    )
    axis.axhline(
        ENERGY_TOLERANCE,
        color="red",
        linestyle="--",
        label=r"Допуск $10^{-6}$",
    )
    axis.invert_xaxis()
    axis.set_xlabel("Шаг RK4 h, с (шаг уменьшается вправо)")
    axis.set_ylabel(r"$|\Delta K-W|/\max(K_0,|W|)$")
    axis.set_title("Изменение кинетической энергии и работа трения")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure_path = save_figure(figure, "energy_balance.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"h={row['step_size_s']:.5g} s, "
            f"dK={row['kinetic_energy_change_j']:.9g} J, "
            f"W={row['friction_work_j']:.9g} J, "
            f"relative error={row['normalized_energy_balance_error']:.6g}"
        )


if __name__ == "__main__":
    main()
