from types import SimpleNamespace

import numpy as np
import pytest

from config import SimulationParams
from numerics.shooting import (
    _minimum_distance_to_path,
    newton_method,
    shoot_to_target,
)


def test_newton_method_solves_system_with_different_parameter_scales():
    solution = newton_method(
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


def test_shoot_to_target_rejects_a_path_through_a_defender(monkeypatch):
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

    with pytest.raises(RuntimeError, match="collides with an obstacle"):
        shoot_to_target(
            start_position=[0.0, 0.0],
            target_position=[4.0, 0.0],
            params=SimulationParams(),
            quadrature_method=lambda *args: 0.0,
            launch_guess=[2.0, 0.0],
            obstacle_positions=[[2.0, 0.0]],
        )


def test_path_distance_uses_segment_interior_not_only_sample_points():
    distance = _minimum_distance_to_path(
        path=np.array([[0.0, 0.0], [2.0, 0.0]]),
        point=np.array([1.0, 0.5]),
    )

    assert distance == pytest.approx(0.5)
