import numpy as np

from config import SimulationParams
from numerics.integrator import rk4_step
from numerics.quadrature import integrate_gauss_legendre
from simulation.single_stone import derivatives


def _advance(initial_state, step_size, final_time, params, nodes):
    state = np.array(initial_state, dtype=float)
    step_count = round(final_time / step_size)
    derivative = lambda value: derivatives(
        value,
        params,
        integrate_gauss_legendre,
        nodes,
    )
    for _ in range(step_count):
        state = rk4_step(derivative, state, step_size)
    return state


def test_rk4_has_fourth_order_position_convergence_for_curling_model():
    initial_state = [0.0, 0.0, 0.2, 0.05, 2.0]
    final_time = 0.4
    params = SimulationParams(beta=0.2, gamma=0.3, u_s=1e-3)
    nodes = 16
    step_sizes = [0.1, 0.05, 0.025]
    reference = _advance(
        initial_state,
        final_time / 128,
        final_time,
        params,
        nodes,
    )
    errors = [
        np.linalg.norm(
            _advance(initial_state, step, final_time, params, nodes)[:2]
            - reference[:2]
        )
        for step in step_sizes
    ]
    observed_orders = [
        np.log(errors[index] / errors[index + 1]) / np.log(2)
        for index in range(len(errors) - 1)
    ]

    assert errors[0] > errors[1] > errors[2]
    assert min(observed_orders) > 3.5