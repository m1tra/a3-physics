from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from simulation.single_stone import Trajectory, simulate_single_stone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.multi_stone import MultiStoneTrajectory


@dataclass
class ShootingSolution:
    speed: float
    angle: float
    trajectory: Trajectory
    position_error: float
    minimum_obstacle_clearance: float
    collision_events: list[tuple[float, int, int]]
    target_stone_trajectory: Trajectory | None
    multi_trajectory: MultiStoneTrajectory | None


def calculate_jacobian(func, q, eps=1e-5):
    q = np.asarray(q, dtype=float)
    if q.ndim != 1:
        raise ValueError("q must be a one-dimensional array")
    if eps <= 0:
        raise ValueError("eps must be positive")

    f0 = np.asarray(func(q), dtype=float)
    J = np.zeros((f0.size, q.size))

    for j in range(q.size):
        step = eps * max(1.0, abs(q[j]))
        dq = np.zeros_like(q)
        dq[j] = step

        f_plus = func(q + dq)
        f_minus = func(q - dq)

        J[:, j] = (f_plus - f_minus) / (2 * step)

    return J


def newton_method(func, q0, tol=1e-5, max_iter=30):
    q = np.array(q0, dtype=float)
    if q.ndim != 1 or q.size == 0:
        raise ValueError("q0 must be a non-empty one-dimensional array")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if q[0] <= 0:
        raise ValueError("the first parameter in q0 must be positive")

    for iteration in range(max_iter):
        F = np.asarray(func(q), dtype=float)
        if F.ndim != 1 or F.size != q.size:
            raise ValueError("func must return a vector matching q0's shape")
        if not np.all(np.isfinite(F)):
            raise RuntimeError("Function returned non-finite residuals")

        if np.linalg.norm(F) < tol:
            return q

        J = calculate_jacobian(func, q)

        try:
            delta = np.linalg.solve(J, F)
        except np.linalg.LinAlgError:
            raise RuntimeError("Jacobian is singular")

        alpha = 1.0
        old_error = np.linalg.norm(F)

        while alpha > 1e-4:
            q_new = q - alpha * delta

            if q_new[0] <= 0:
                alpha *= 0.5
                continue

            new_residual = np.asarray(func(q_new), dtype=float)
            if (
                np.all(np.isfinite(new_residual))
                and np.linalg.norm(new_residual) < old_error
            ):
                break

            alpha *= 0.5

        if alpha <= 1e-4:
            raise RuntimeError("Newton method did not converge")

        q = q_new

    raise RuntimeError("Maximum number of iterations reached")


def broyden_method(func, q0, tol=1e-5, max_iter=30, eps=1e-5):
    """Solve a square nonlinear system with Broyden's first method."""
    q = np.asarray(q0, dtype=float).copy()
    if q.ndim != 1 or q.size == 0:
        raise ValueError("q0 must be a non-empty one-dimensional array")
    if tol <= 0 or eps <= 0:
        raise ValueError("tol and eps must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if q[0] <= 0:
        raise ValueError("the first parameter in q0 must be positive")

    residual = np.asarray(func(q), dtype=float)
    if residual.ndim != 1 or residual.size != q.size:
        raise ValueError("func must return a vector matching q0's shape")
    if not np.all(np.isfinite(residual)):
        raise RuntimeError("Function returned non-finite residuals")
    if np.linalg.norm(residual) < tol:
        return q

    jacobian = calculate_jacobian(func, q, eps=eps)
    for _ in range(max_iter):
        if not np.all(np.isfinite(jacobian)):
            jacobian = calculate_jacobian(func, q, eps=eps)
        try:
            direction = np.linalg.solve(jacobian, residual)
        except np.linalg.LinAlgError:
            jacobian = calculate_jacobian(func, q, eps=eps)
            try:
                direction = np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError as error:
                raise RuntimeError("Broyden Jacobian is singular") from error

        old_error = np.linalg.norm(residual)
        alpha = 1.0
        while alpha > 1e-4:
            candidate = q - alpha * direction
            if candidate[0] <= 0:
                alpha *= 0.5
                continue
            candidate_residual = np.asarray(func(candidate), dtype=float)
            if (
                np.all(np.isfinite(candidate_residual))
                and np.linalg.norm(candidate_residual) < old_error
            ):
                break
            alpha *= 0.5

        if alpha <= 1e-4:
            raise RuntimeError("Broyden method did not converge")

        step = candidate - q
        residual_change = candidate_residual - residual
        denominator = float(np.dot(step, step))
        if denominator > np.finfo(float).eps:
            jacobian += np.outer(
                residual_change - jacobian @ step,
                step,
            ) / denominator
        else:
            jacobian = calculate_jacobian(func, candidate, eps=eps)

        q = candidate
        residual = candidate_residual
        if np.linalg.norm(residual) < tol:
            return q

    raise RuntimeError("Broyden method reached maximum iterations")


def _minimum_distance_to_path(path, point):
    path = np.asarray(path, dtype=float)
    point = np.asarray(point, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] == 0:
        raise ValueError("path must have shape (n, 2) with n >= 1")
    if point.shape != (2,):
        raise ValueError("obstacle positions must have shape (2,)")
    if path.shape[0] == 1:
        return float(np.linalg.norm(path[0] - point))

    segments = path[1:] - path[:-1]
    lengths_squared = np.einsum("ij,ij->i", segments, segments)
    offsets = point - path[:-1]
    fractions = np.zeros_like(lengths_squared)
    nonzero = lengths_squared > 0
    fractions[nonzero] = (
        np.einsum("ij,ij->i", offsets[nonzero], segments[nonzero])
        / lengths_squared[nonzero]
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    closest = path[:-1] + fractions[:, None] * segments
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


def shoot_to_target(
    start_position,
    target_position,
    params,
    quadrature_method,
    launch_guess,
    initial_omega=0.0,
    obstacle_positions=(),
    stone_radius=None,
    n_steps=100,
    step_init=0.001,
    max_time=60.0,
    velocity_tolerance=1e-3,
    omega_tolerance=1e-3,
    integration_tolerance=1e-5,
    position_tolerance=0.01,
    max_iter=30,
    collision_restitution=0.5,
    collision_friction=0.1,
    target_stone_index=None,
    collision_step=None,
    root_solver=newton_method,
):
    """Find launch speed and angle for a delivery or take-out shot.

    The angle is measured in radians counterclockwise from the positive x-axis.
    Obstacle positions are initial centers of stones participating in the
    collision-aware simulation. ``target_stone_index`` selects which obstacle
    stone's final position the Newton solve should match.
    """
    start = np.asarray(start_position, dtype=float)
    target = np.asarray(target_position, dtype=float)
    guess = np.asarray(launch_guess, dtype=float)
    obstacles = np.asarray(obstacle_positions, dtype=float)

    if start.shape != (2,) or target.shape != (2,):
        raise ValueError("start_position and target_position must have shape (2,)")
    if guess.shape != (2,) or guess[0] <= 0:
        raise ValueError("launch_guess must be [positive_speed, angle]")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(target)):
        raise ValueError("start and target positions must be finite")
    if not np.all(np.isfinite(guess)) or not np.isfinite(initial_omega):
        raise ValueError("launch parameters must be finite")
    if obstacles.size == 0:
        obstacles = np.empty((0, 2), dtype=float)
    elif obstacles.ndim == 1 and obstacles.shape == (2,):
        obstacles = obstacles.reshape(1, 2)
    elif obstacles.ndim != 2 or obstacles.shape[1] != 2:
        raise ValueError("obstacle_positions must have shape (n, 2)")
    if not np.all(np.isfinite(obstacles)):
        raise ValueError("obstacle positions must be finite")
    if target_stone_index is not None:
        if not isinstance(target_stone_index, (int, np.integer)):
            raise ValueError("target_stone_index must be an integer")
        if target_stone_index < 0 or target_stone_index >= obstacles.shape[0]:
            raise ValueError("target_stone_index must identify an obstacle stone")

    clearance_radius = (
        params.outer_radius if stone_radius is None else float(stone_radius)
    )
    if clearance_radius <= 0:
        raise ValueError("stone_radius must be positive")
    if position_tolerance <= 0:
        raise ValueError("position_tolerance must be positive")
    if collision_step is not None and collision_step <= 0:
        raise ValueError("collision_step must be positive")

    last_evaluation = {
        "parameters": None,
        "trajectory": None,
        "multi_trajectory": None,
        "target_stone_trajectory": None,
    }

    def simulate_launch(parameters):
        speed, angle = parameters
        initial_state = np.array([
            start[0],
            start[1],
            speed * np.cos(angle),
            speed * np.sin(angle),
            initial_omega,
        ])
        multi_trajectory = None
        if obstacles.size:
            from simulation.multi_stone import simulate_multiple_stones

            initial_stones = np.vstack((
                initial_state,
                np.column_stack((
                    obstacles,
                    np.zeros((obstacles.shape[0], 3)),
                )),
            ))
            multi_trajectory = simulate_multiple_stones(
                initial_states=initial_stones,
                params=params,
                quadrature_method=quadrature_method,
                n_steps=n_steps,
                step_init=(
                    params.dt_max if collision_step is None else collision_step
                ),
                max_time=max_time,
                velocity_tolerance=velocity_tolerance,
                omega_tolerance=omega_tolerance,
                restitution=collision_restitution,
                mu_hit=collision_friction,
                stone_radius=clearance_radius,
            )
            trajectory = multi_trajectory.stone_trajectories[0]
            target_stone_trajectory = (
                None
                if target_stone_index is None
                else multi_trajectory.stone_trajectories[target_stone_index + 1]
            )
        else:
            trajectory = simulate_single_stone(
                initial_state=initial_state,
                params=params,
                quadrature_method=quadrature_method,
                n_steps=n_steps,
                step_init=step_init,
                max_time=max_time,
                velocity_tolerance=velocity_tolerance,
                omega_tolerance=omega_tolerance,
                tol=integration_tolerance,
            )
            target_stone_trajectory = None
        last_evaluation["parameters"] = np.array(parameters, dtype=float).copy()
        last_evaluation["trajectory"] = trajectory
        last_evaluation["multi_trajectory"] = multi_trajectory
        last_evaluation["target_stone_trajectory"] = target_stone_trajectory
        return target_stone_trajectory or trajectory

    def residual(parameters):
        trajectory = simulate_launch(parameters)
        return trajectory.final_position - target

    solution = root_solver(
        residual,
        guess,
        tol=position_tolerance,
        max_iter=max_iter,
    )
    speed, angle = solution
    trajectory = last_evaluation["trajectory"]
    multi_trajectory = last_evaluation["multi_trajectory"]
    target_stone_trajectory = last_evaluation["target_stone_trajectory"]
    evaluated_parameters = last_evaluation["parameters"]
    if not np.array_equal(evaluated_parameters, solution):
        simulate_launch(solution)
        trajectory = last_evaluation["trajectory"]
        multi_trajectory = last_evaluation["multi_trajectory"]
        target_stone_trajectory = last_evaluation["target_stone_trajectory"]

    objective_trajectory = target_stone_trajectory or trajectory
    final_speed = float(objective_trajectory.speed[-1])
    if (
        final_speed > velocity_tolerance
        or abs(float(objective_trajectory.omega[-1])) > omega_tolerance
    ):
        raise RuntimeError(
            "The stone did not stop before max_time; increase max_time "
            "or check the physical parameters"
        )
    if target_stone_index is not None:
        target_simulation_index = target_stone_index + 1
        if not any(
            target_simulation_index in event[1:]
            for event in multi_trajectory.collision_events
        ):
            raise RuntimeError(
                "The shot did not collide with the selected target stone; "
                "try a different initial speed and angle"
            )

    collision_events = []
    if multi_trajectory is None:
        path = np.column_stack((trajectory.x, trajectory.y))
        minimum_clearance = float("inf")
        for obstacle in obstacles:
            clearance = (
                _minimum_distance_to_path(path, obstacle)
                - 2.0 * clearance_radius
            )
            minimum_clearance = min(minimum_clearance, clearance)
            if clearance < 0:
                raise RuntimeError(
                    "Newton converged to a shot that collides with an obstacle; "
                    "try an initial angle on the other side of the defender"
                )
    else:
        minimum_clearance = float(np.min(
            multi_trajectory.minimum_clearances[0]
        ))
        collision_events = multi_trajectory.collision_events

    return ShootingSolution(
        speed=float(speed),
        angle=float(angle),
        trajectory=trajectory,
        position_error=float(
            np.linalg.norm(objective_trajectory.final_position - target)
        ),
        minimum_obstacle_clearance=minimum_clearance,
        collision_events=collision_events,
        target_stone_trajectory=target_stone_trajectory,
        multi_trajectory=multi_trajectory,
    )