from config import SimulationParams
from numerics.quadrature import integrate_gauss_legendre
from numerics.shooting import shoot_to_target


def main():
    solution = shoot_to_target(
        start_position=[0.0, 0.0],
        target_position=[28.0, 0.0],
        params=SimulationParams(beta=0.0),
        quadrature_method=integrate_gauss_legendre,
        launch_guess=[2.5, 0.0],
        initial_omega=0.0,
        n_steps=8,
        velocity_tolerance=0.02,
        omega_tolerance=0.02,
        integration_tolerance=1e-3,
        position_tolerance=0.05,
    )

    print(f"Launch speed: {solution.speed:.4f} m/s")
    print(f"Launch angle: {solution.angle:.6f} rad")
    print(f"Final position: {solution.trajectory.final_position} m")
    print(f"Position error: {solution.position_error:.4f} m")


if __name__ == "__main__":
    main()