import csv

import matplotlib.pyplot as plt
import numpy as np

from config import SimulationParams
from numerics.integrator import rk4_step
from numerics.quadrature import integrate_gauss_legendre
from research_utils import RESULTS_DIR, save_figure
from simulation.single_stone import derivatives


INITIAL_STATE = np.array([0.0, 0.0, 0.2, 0.05, 2.0])
FINAL_TIME = 0.4
LENGTH_SCALE = 28.0
STEP_SIZES = [0.1, 0.05, 0.025, 0.0125]
REFERENCE_STEPS = 512
QUADRATURE_NODES = 48


def _simulate(step_size, params):
    state = INITIAL_STATE.copy()
    step_count = round(FINAL_TIME / step_size)
    derivative = lambda value: derivatives(
        value,
        params,
        integrate_gauss_legendre,
        QUADRATURE_NODES,
    )
    for _ in range(step_count):
        state = rk4_step(derivative, state, step_size)
    return state


def main():
    params = SimulationParams(beta=0.2, gamma=0.3, u_s=1e-3)
    reference = _simulate(FINAL_TIME / REFERENCE_STEPS, params)
    rows = []

    for step_size in STEP_SIZES:
        final_state = _simulate(step_size, params)
        position_error = float(np.linalg.norm(final_state[:2] - reference[:2]))
        rows.append({
            "step_size_s": step_size,
            "final_position_error_m": position_error,
            "normalized_position_error": position_error / LENGTH_SCALE,
            "final_x_m": float(final_state[0]),
            "final_y_m": float(final_state[1]),
            "reference_step_s": FINAL_TIME / REFERENCE_STEPS,
            "quadrature_nodes": QUADRATURE_NODES,
        })

    log_steps = np.log([row["step_size_s"] for row in rows])
    log_errors = np.log([row["final_position_error_m"] for row in rows])
    observed_order, intercept = np.polyfit(log_steps, log_errors, 1)
    for row in rows:
        row["observed_order"] = float(observed_order)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "integrator_order.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.loglog(
        [row["step_size_s"] for row in rows],
        [row["final_position_error_m"] for row in rows],
        marker="o",
        linewidth=2,
        label="RK4, модель кёрлинга",
    )
    fitted_steps = np.array([row["step_size_s"] for row in rows])
    axis.loglog(
        fitted_steps,
        np.exp(intercept) * fitted_steps**observed_order,
        "--",
        label=f"Наклон: порядок {observed_order:.3f}",
    )
    axis.set_xlabel("Шаг RK4 h, с")
    axis.set_ylabel("Ошибка конечного положения, м")
    axis.set_title("Сходимость RK4 при почти нулевом скольжении")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure_path = save_figure(figure, "integrator_order.png")

    print(f"Observed order: {observed_order:.6f}")
    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    for row in rows:
        print(
            f"h={row['step_size_s']:.5g} s, "
            f"error={row['final_position_error_m']:.6g} m, "
            f"normalized={row['normalized_position_error']:.6g}"
        )


if __name__ == "__main__":
    main()
