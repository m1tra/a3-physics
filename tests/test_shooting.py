from types import SimpleNamespace

import numpy as np
import pytest

from config import SimulationParams
from numerics.shooting import (
    _minimum_distance_to_path,
    broyden_method,
    newton_method,
    shoot_to_target,
)


def test_newton_method_solves_system_with_different_parameter_scales():
    solution = newton_method(
        lambda q: np.array([q[0] ** 2 - 4.0, q[1] - 0.25]),
        q0=np.array([1.0, 1.0]),
    )

    np.testing.assert_allclose(solution, [2.0, 0.25], atol=1e-5)


def test_broyden_method_solves_nonlinear_system():
    solution = broyden_method(
        lambda q: np.array([q[0] ** 2 - 4.0, q[1] - 0.25]),
        q0=np.array([1.0, 1.0]),
    )

    np.testing.assert_allclose(solution, [2.0, 0.25], atol=1e-5)


def test_shoot_to_target_finds_speed_and_angle(monkeypatch):
    def fake_simulate_single_stone(initial_state, **kwargs):
        x, y, vx, vy, omega = initial_state
        final_position = np.array([x + 2.0 * vx, y + 2.0 * vy])
        return SimpleNamespace(
            final_position=final_position,
            x=np.array([x, final_position[0]]),
            y=np.array([y, final_position[1]]),
            speed=np.array([np.hypot(vx, vy), 0.0]),
            omega=np.array([omega, 0.0]),
        )

    monkeypatch.setattr(
        "numerics.shooting.simulate_single_stone",
        fake_simulate_single_stone,
    )

    result = shoot_to_target(
        start_position=[0.0, 0.0],
        target_position=[4.0, 2.0],
        params=SimulationParams(),
        quadrature_method=lambda *args: 0.0,
        launch_guess=[1.5, 0.2],
        velocity_tolerance=1e-3,
        omega_tolerance=1e-3,
        position_tolerance=1e-8,
    )

    assert result.speed == pytest.approx(np.sqrt(5.0), abs=1e-5)
    assert result.angle == pytest.approx(np.arctan2(2.0, 4.0), abs=1e-5)
    assert result.position_error < 0.01


def test_shooting_with_guards_runs_collision_aware_simulation(monkeypatch):
    observed = {}

    def fake_multi_stone_simulation(initial_states, **kwargs):
        observed["initial_states"] = initial_states
        x, y, vx, vy, omega = initial_states[0]
        final_position = np.array([x + 2.0 * vx, y + 2.0 * vy])
        trajectory = SimpleNamespace(
            final_position=final_position,
            x=np.array([x, final_position[0]]),
            y=np.array([y, final_position[1]]),
            speed=np.array([np.hypot(vx, vy), 0.0]),
            omega=np.array([omega, 0.0]),
        )
        return SimpleNamespace(
            stone_trajectories=[trajectory, trajectory],
            minimum_clearances=np.array([0.2, 0.2]),
            collision_events=[(0.5, 0, 1)],
        )

    monkeypatch.setattr(
        "simulation.multi_stone.simulate_multiple_stones",
        fake_multi_stone_simulation,
    )

    result = shoot_to_target(
        start_position=[0.0, 0.0],
        target_position=[4.0, 2.0],
        params=SimulationParams(),
        quadrature_method=lambda *args: 0.0,
        launch_guess=[1.5, 0.2],
        obstacle_positions=[[2.0, 0.4]],
        position_tolerance=1e-8,
    )

    assert observed["initial_states"].shape == (2, 5)
    np.testing.assert_allclose(observed["initial_states"][1], [2, 0.4, 0, 0, 0])
    assert result.collision_events == [(0.5, 0, 1)]
    assert result.minimum_obstacle_clearance == pytest.approx(0.2)


def test_shooting_can_target_a_stone_after_collision(monkeypatch):
    def fake_multi_stone_simulation(initial_states, **kwargs):
        x, y, vx, vy, omega = initial_states[0]
        stopped_projectile = SimpleNamespace(
            final_position=np.array([x, y]),
            x=np.array([x, x]),
            y=np.array([y, y]),
            speed=np.array([0.0, 0.0]),
            omega=np.array([0.0, 0.0]),
        )
        displaced_stone = SimpleNamespace(
            final_position=np.array([x + 2.0 * vx, y + 2.0 * vy]),
            x=np.array([initial_states[1, 0], x + 2.0 * vx]),
            y=np.array([initial_states[1, 1], y + 2.0 * vy]),
            speed=np.array([np.hypot(vx, vy), 0.0]),
            omega=np.array([0.0, 0.0]),
        )
        return SimpleNamespace(
            stone_trajectories=[stopped_projectile, displaced_stone],
            minimum_clearances=np.array([0.0, 0.0]),
            collision_events=[(0.5, 0, 1)],
        )

    monkeypatch.setattr(
        "simulation.multi_stone.simulate_multiple_stones",
        fake_multi_stone_simulation,
    )

    result = shoot_to_target(
        start_position=[0.0, 0.0],
        target_position=[4.0, 2.0],
        params=SimulationParams(),
        quadrature_method=lambda *args: 0.0,
        launch_guess=[1.5, 0.2],
        obstacle_positions=[[2.0, 0.4]],
        target_stone_index=0,
        position_tolerance=1e-8,
    )

    assert result.target_stone_trajectory is not None
    np.testing.assert_allclose(
        result.target_stone_trajectory.final_position,
        [4.0, 2.0],
        atol=1e-5,
    )
    assert result.position_error < 1e-5
    assert result.collision_events == [(0.5, 0, 1)]


def test_path_distance_uses_segment_interior_not_only_sample_points():
    distance = _minimum_distance_to_path(
        path=np.array([[0.0, 0.0], [2.0, 0.0]]),
        point=np.array([1.0, 0.5]),
    )

    assert distance == pytest.approx(0.5)
