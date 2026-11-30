import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from config import SimulationParams
from numerics.quadrature import (
    integrate_gauss_legendre,
    integrate_simpson,
    integrate_trapezoidal,
)
from physics.model import Model
from research_utils import RESULTS_DIR, save_figure


METHODS = {
    "Trapezoid": integrate_trapezoidal,
    "Simpson": integrate_simpson,
    "Gauss-Legendre": integrate_gauss_legendre,
}
NODE_COUNTS = [8, 16, 32, 64, 128, 256]
REGULARIZATIONS = [1e-2, 1e-3, 1e-4]
CASES = {
    "smooth": (2.2, 1.0),
    "near_zero_slip": (0.125, 2.0),
}


def _integrated_loads(params, velocity, omega, method, nodes):
    model = Model(
        mass_centre_velocity=np.asarray(velocity, dtype=float),
        ang_speed=omega,
        params=params,
        distance=0.0,
    )
    force, torque = model.calculate_friction(method, nodes)
    return np.array([force[0], force[1], torque])


def _reference_loads(params, velocity, omega):
    model = Model(
        mass_centre_velocity=np.asarray(velocity, dtype=float),
        ang_speed=omega,
        params=params,
        distance=0.0,
    )

    def local_load(phi):
        point_velocity = model.velocity_local(phi)
        normalized_velocity = model.normalized_velocity_local(point_velocity)
        friction = model.mu_local(phi, point_velocity)
        pressure = model.pressure_local(phi)
        force = -friction * pressure * normalized_velocity * model.small_radius
        tangent = np.array([-np.sin(phi), np.cos(phi)])
        torque = (
            -friction * pressure * np.dot(tangent, normalized_velocity)
            * model.small_radius**2
        )
        return force, torque

    def component(index):
        return lambda phi: local_load(phi)[0][index]

    split_points = [np.pi / 2, 3 * np.pi / 2]
    return np.array([
        quad(component(index), 0.0, 2 * np.pi, points=split_points,
             epsabs=1e-11, epsrel=1e-11, limit=500)[0]
        for index in range(2)
    ] + [
        quad(lambda phi: local_load(phi)[1], 0.0, 2 * np.pi,
             points=split_points, epsabs=1e-11, epsrel=1e-11,
             limit=500)[0]
    ])


def main():
    rows = []
    figure, axes = plt.subplots(
        len(REGULARIZATIONS),
        len(CASES),
        figsize=(13, 12),
        sharex=True,
    )
    for row_index, u_s in enumerate(REGULARIZATIONS):
        for column_index, (case_name, (speed, omega)) in enumerate(CASES.items()):
            params = SimulationParams(u_s=u_s, beta=0.2, gamma=0.4)
            reference = _reference_loads(
                params,
                [speed, 0.0],
                omega,
            )
            scale = max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
            axis = axes[row_index, column_index]

            for method_name, method in METHODS.items():
                errors = []
                for nodes in NODE_COUNTS:
                    value = _integrated_loads(
                        params, [speed, 0.0], omega, method, nodes
                    )
                    error = float(np.linalg.norm(value - reference) / scale)
                    errors.append(error)
                    rows.append({
                        "case": case_name,
                        "speed_m_s": speed,
                        "omega_rad_s": omega,
                        "u_s_m_s": u_s,
                        "method": method_name,
                        "nodes_parameter": nodes,
                        "relative_load_error": error,
                        "reference_method": "scipy.integrate.quad",
                    })
                axis.loglog(NODE_COUNTS, errors, marker="o", label=method_name)

            axis.set_title(
                f"{case_name}: v={speed:g} m/s, ω={omega:g} rad/s, "
                f"u_s={u_s:g} m/s"
            )
            axis.set_xlabel("Nodes (divisions for Newton-Cotes)")
            axis.set_ylabel("Relative force/torque error")
            axis.grid(True, which="both", alpha=0.3)
            axis.legend()

    figure.suptitle(
        "Quadrature convergence for smooth and near-zero-slip motion "
        "(reference: adaptive SciPy quad)"
    )
    figure.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "quadrature_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    figure_path = save_figure(figure, "quadrature_comparison.png")

    print(f"CSV: {csv_path}")
    print(f"Figure: {figure_path}")
    radius = SimulationParams().small_radius
    for case_name, (speed, omega) in CASES.items():
        slip = abs(speed - abs(omega) * radius)
        print(f"{case_name}: min-ring slip estimate = {slip:.6g} m/s")


if __name__ == "__main__":
    main()