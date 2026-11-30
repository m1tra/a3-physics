from dataclasses import dataclass

import numpy as np

from config import SimulationParams
from numerics.integrator import rk4_step
from physics.collision import (
    apply_collision,
    collision_timestep_limit,
    find_collision_time,
)
from simulation.single_stone import Trajectory, derivatives


@dataclass
class MultiStoneTrajectory:
    time: np.ndarray
    states: np.ndarray
    collision_events: list[tuple[float, int, int]]
    minimum_clearances: np.ndarray

    @property
    def stone_trajectories(self) -> list[Trajectory]:
        return [
            Trajectory(
                time=self.time,
                x=self.states[:, index, 0],
                y=self.states[:, index, 1],
                speed_x=self.states[:, index, 2],
                speed_y=self.states[:, index, 3],
                omega=self.states[:, index, 4],
            )
            for index in range(self.states.shape[1])
        ]


def _minimum_relative_distance(start1, end1, start2, end2):
    relative_start = start2[:2] - start1[:2]
    relative_change = (end2[:2] - start2[:2]) - (end1[:2] - start1[:2])
    length_squared = float(np.dot(relative_change, relative_change))
    if length_squared == 0:
        return float(np.linalg.norm(relative_start))

    fraction = np.clip(
        -np.dot(relative_start, relative_change) / length_squared,
        0.0,
        1.0,
    )
    return float(np.linalg.norm(relative_start + fraction * relative_change))


def simulate_multiple_stones(
    initial_states,
    params: SimulationParams,
    quadrature_method,
    n_steps: int = 100,
    step_init: float = 0.01,
    max_time: float = 60.0,
    velocity_tolerance: float = 1e-3,
    omega_tolerance: float = 1e-3,
    restitution: float = 0.5,
    mu_hit: float = 0.1,
    stone_radius: float | None = None,
    collision_alpha: float = 0.25,
    collision_tolerance: float = 1e-7,
    max_collisions_per_step: int = 10,
) -> MultiStoneTrajectory:
    """Integrate stones with friction and resolve impacts during each step.

    Each input row is ``[x, y, vx, vy, omega]``. Stones share the physical
    parameters in ``params``; a stone that reaches both stop thresholds stays
    at rest until an impact sets it in motion again.
    """
    states = np.asarray(initial_states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 5 or states.shape[0] < 1:
        raise ValueError("initial_states must have shape (n_stones, 5)")
    if not np.all(np.isfinite(states)):
        raise ValueError("initial_states must contain only finite values")
    if step_init <= 0 or max_time <= 0:
        raise ValueError("step_init and max_time must be positive")
    if velocity_tolerance < 0 or omega_tolerance < 0:
        raise ValueError("stop tolerances must be non-negative")
    if restitution < 0 or mu_hit < 0:
        raise ValueError("restitution and mu_hit must be non-negative")
    if max_collisions_per_step < 1:
        raise ValueError("max_collisions_per_step must be at least 1")

    stone_count = states.shape[0]
    stone_radius = params.outer_radius if stone_radius is None else stone_radius
    collision_radius = 2.0 * stone_radius
    if stone_radius <= 0:
        raise ValueError("params.outer_radius must be positive")

    collision_events = []
    minimum_clearance = np.full(stone_count, np.inf)
    for first in range(stone_count):
        for second in range(first + 1, stone_count):
            separation = np.linalg.norm(states[second, :2] - states[first, :2])
            if separation < collision_radius - collision_tolerance:
                raise ValueError("initial stone positions overlap")
            if separation <= collision_radius + collision_tolerance:
                contact1, contact2 = apply_collision(
                    states[first],
                    states[second],
                    params.mass,
                    params.mass,
                    params.inertia,
                    params.inertia,
                    stone_radius,
                    restitution,
                    mu_hit,
                )
                if not (
                    np.allclose(contact1, states[first])
                    and np.allclose(contact2, states[second])
                ):
                    states[first] = contact1
                    states[second] = contact2
                    collision_events.append((0.0, first, second))
                    minimum_clearance[first] = 0.0
                    minimum_clearance[second] = 0.0

    def make_derivative():
        def evaluate(current_state):
            if (
                np.linalg.norm(current_state[2:4]) <= velocity_tolerance
                and abs(current_state[4]) <= omega_tolerance
            ):
                return np.zeros(5)
            return derivatives(
                current_state,
                params,
                quadrature_method,
                n_steps,
            )

        return evaluate

    def advance_one(stone_state, derivative, elapsed):
        if elapsed == 0:
            return stone_state.copy()
        return rk4_step(derivative, stone_state, elapsed)

    def candidate_pairs(end_states, elapsed):
        pairs = []
        for first in range(stone_count):
            for second in range(first + 1, stone_count):
                relative_position = states[second, :2] - states[first, :2]
                relative_velocity = states[second, 2:4] - states[first, 2:4]
                relative_speed_squared = float(
                    np.dot(relative_velocity, relative_velocity)
                )
                closest_time = 0.0
                if relative_speed_squared > 0:
                    closest_time = float(np.clip(
                        -np.dot(relative_position, relative_velocity)
                        / relative_speed_squared,
                        0.0,
                        elapsed,
                    ))
                predicted_distance = np.linalg.norm(
                    relative_position + closest_time * relative_velocity
                )
                chord_distance = _minimum_relative_distance(
                    states[first],
                    end_states[first],
                    states[second],
                    end_states[second],
                )
                if min(predicted_distance, chord_distance) <= (
                    collision_radius + stone_radius * 0.5
                ):
                    pairs.append((first, second))
        return pairs

    time = 0.0
    times = [time]
    history = [states.copy()]
    derivatives_by_stone = [make_derivative() for _ in states]

    while time < max_time:
        if np.all(
            np.linalg.norm(states[:, 2:4], axis=1) <= velocity_tolerance
        ) and np.all(np.abs(states[:, 4]) <= omega_tolerance):
            break

        step = min(step_init, max_time - time)
        remaining = step
        step_collisions = 0

        while remaining > collision_tolerance:
            end_states = np.vstack([
                advance_one(state, derivative, remaining)
                for state, derivative in zip(states, derivatives_by_stone)
            ])

            pairs = candidate_pairs(end_states, remaining)
            limited_step = remaining
            for first, second in pairs:
                limited_step = min(
                    limited_step,
                    collision_timestep_limit(
                        states[first],
                        states[second],
                        stone_radius,
                        remaining,
                        alpha=collision_alpha,
                    ),
                )
            if limited_step < remaining - collision_tolerance:
                remaining = limited_step
                end_states = np.vstack([
                    advance_one(state, derivative, remaining)
                    for state, derivative in zip(states, derivatives_by_stone)
                ])
                pairs = candidate_pairs(end_states, remaining)

            earliest = None
            for first, second in pairs:
                collision = find_collision_time(
                    states[first],
                    states[second],
                    time,
                    remaining,
                    stone_radius,
                    lambda state, _start, elapsed, derivative=derivatives_by_stone[first]:
                        advance_one(state, derivative, elapsed),
                    lambda state, _start, elapsed, derivative=derivatives_by_stone[second]:
                        advance_one(state, derivative, elapsed),
                    n_samples=8,
                    tolerance=collision_tolerance,
                )
                if collision is None:
                    continue

                collision_time, state1_at_contact, state2_at_contact = collision
                if earliest is None or collision_time < earliest[0]:
                    earliest = (
                        collision_time,
                        first,
                        second,
                        state1_at_contact,
                        state2_at_contact,
                    )

            if earliest is None:
                start_states = states.copy()
                states = end_states
                for index in range(stone_count):
                    if (
                        np.linalg.norm(states[index, 2:4]) <= velocity_tolerance
                        and abs(states[index, 4]) <= omega_tolerance
                    ):
                        states[index, 2:5] = 0.0
                for first in range(stone_count):
                    for second in range(first + 1, stone_count):
                        minimum_clearance[first] = min(
                            minimum_clearance[first],
                            _minimum_relative_distance(
                                start_states[first],
                                states[first],
                                start_states[second],
                                states[second],
                            ) - collision_radius,
                        )
                        minimum_clearance[second] = min(
                            minimum_clearance[second],
                            _minimum_relative_distance(
                                start_states[first],
                                states[first],
                                start_states[second],
                                states[second],
                            ) - collision_radius,
                        )
                time += remaining
                remaining = 0.0
                break

            collision_time, first, second, contact1, contact2 = earliest
            elapsed = max(0.0, collision_time)
            step_start_states = states.copy()
            states = np.vstack([
                advance_one(state, derivative, elapsed)
                for state, derivative in zip(states, derivatives_by_stone)
            ])
            states[first] = contact1
            states[second] = contact2
            for first_index in range(stone_count):
                for second_index in range(first_index + 1, stone_count):
                    clearance = _minimum_relative_distance(
                        step_start_states[first_index],
                        states[first_index],
                        step_start_states[second_index],
                        states[second_index],
                    ) - collision_radius
                    minimum_clearance[first_index] = min(
                        minimum_clearance[first_index], clearance
                    )
                    minimum_clearance[second_index] = min(
                        minimum_clearance[second_index], clearance
                    )
            states[first], states[second] = apply_collision(
                states[first],
                states[second],
                params.mass,
                params.mass,
                params.inertia,
                params.inertia,
                stone_radius,
                restitution,
                mu_hit,
            )

            remaining -= elapsed
            time += elapsed
            collision_events.append((time, first, second))
            if time > times[-1]:
                times.append(time)
                history.append(states.copy())
            else:
                history[-1] = states.copy()
            step_collisions += 1
            if step_collisions > max_collisions_per_step:
                raise RuntimeError(
                    "Too many impacts in one integration step; reduce step_init"
                )

        if remaining > 0:
            states = np.vstack([
                advance_one(state, derivative, remaining)
                for state, derivative in zip(states, derivatives_by_stone)
            ])
            time += remaining
            remaining = 0.0

        if time < max_time and (not times or time > times[-1]):
            times.append(time)
            history.append(states.copy())

    if times[-1] < time:
        times.append(time)
        history.append(states.copy())

    return MultiStoneTrajectory(
        time=np.asarray(times),
        states=np.asarray(history),
        collision_events=collision_events,
        minimum_clearances=minimum_clearance,
    )