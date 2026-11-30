import numpy as np
import pytest

from physics.collision import (
    apply_collision,
    collision_timestep_limit,
    find_collision_time,
)


def _linear_advance(state, start_time, elapsed):
    advanced = state.copy()
    advanced[:2] += advanced[2:4] * elapsed
    return advanced


def test_find_collision_time_detects_pass_through_between_samples():
    state1 = np.array([-2.5, 0.0, 100.0, 0.0, 0.0])
    state2 = np.array([2.5, 0.0, -100.0, 0.0, 0.0])

    result = find_collision_time(
        state1,
        state2,
        t=0.0,
        dt=1.0,
        radius=1.0,
        advance1=_linear_advance,
        advance2=_linear_advance,
    )

    assert result is not None
    collision_time, collision_state1, collision_state2 = result
    assert collision_time == pytest.approx(0.015, abs=1e-8)
    assert np.linalg.norm(collision_state1[:2] - collision_state2[:2]) == pytest.approx(
        2.0, abs=2e-6
    )


def test_find_collision_time_returns_none_when_trajectories_do_not_touch():
    state1 = np.array([-3.0, 0.0, 0.0, 0.0, 0.0])
    state2 = np.array([3.0, 0.0, 0.0, 0.0, 0.0])

    result = find_collision_time(
        state1,
        state2,
        t=0.0,
        dt=1.0,
        radius=1.0,
        advance1=_linear_advance,
        advance2=_linear_advance,
    )

    assert result is None


def test_collision_timestep_limit_bounds_relative_travel():
    state1 = np.array([0.0, 0.0, 4.0, 0.0, 0.0])
    state2 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

    step = collision_timestep_limit(
        state1, state2, radius=0.5, dt_max=1.0, alpha=0.2
    )

    assert step == pytest.approx(0.025)
    assert np.linalg.norm(state1[2:4] - state2[2:4]) * step <= 0.2 * 0.5


def test_apply_collision_conserves_linear_and_angular_momentum():
    radius = 1.0
    mass = 2.0
    inertia = 1.0
    state1 = np.array([-radius, 0.0, 1.0, 1.0, 0.0])
    state2 = np.array([radius, 0.0, -1.0, -1.0, 0.0])

    before_linear = mass * (state1[2:4] + state2[2:4])
    before_angular = (
        mass
        * (
            state1[0] * state1[3]
            - state1[1] * state1[2]
            + state2[0] * state2[3]
            - state2[1] * state2[2]
        )
        + inertia * (state1[4] + state2[4])
    )

    result1, result2 = apply_collision(
        state1,
        state2,
        mass1=mass,
        mass2=mass,
        inertia1=inertia,
        inertia2=inertia,
        radius=radius,
        restitution=0.5,
        mu_hit=0.5,
    )

    after_linear = mass * (result1[2:4] + result2[2:4])
    after_angular = (
        mass
        * (
            result1[0] * result1[3]
            - result1[1] * result1[2]
            + result2[0] * result2[3]
            - result2[1] * result2[2]
        )
        + inertia * (result1[4] + result2[4])
    )

    np.testing.assert_allclose(after_linear, before_linear)
    assert after_angular == pytest.approx(before_angular)
    assert result1[4] != 0.0
    assert result2[4] != 0.0