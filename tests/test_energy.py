import numpy as np

from analysis.energy import friction_power, kinetic_energy
from config import SimulationParams
from numerics.integrator import rk4_step
from numerics.quadrature import integrate_gauss_legendre, integrate_simpson
from simulation.single_stone import derivatives


def _energy_balance(step_size):
    final_time = 2.0
    step_count = round(final_time / step_size)
    params = SimulationParams(beta=0.2, gamma=0.3, u_s=1e-3)
    initial_state = np.array([0.0, 0.0, 2.2, 0.1, 2.0])
    derivative = lambda state: derivatives(
        state,
        params,
        integrate_gauss_legendre,
        16,
    )
    states = [initial_state]
    for _ in range(step_count):
        states.append(rk4_step(derivative, states[-1], step_size))

    powers = [
        friction_power(state, params, integrate_gauss_legendre, 16)
        for state in states
    ]
    work = integrate_simpson(
        lambda time: powers[int(round(time / step_size))],
        0.0,
        final_time,
        step_count,
    )
    energy_change = kinetic_energy(states[-1], params) - kinetic_energy(
        states[0], params
    )
    relative_error = abs(energy_change - work) / max(
        kinetic_energy(states[0], params),
        abs(work),
    )
    return energy_change, work, relative_error


def test_friction_work_matches_kinetic_energy_loss_and_converges():
    coarse, middle, fine = [
        _energy_balance(step_size)
        for step_size in (0.5, 0.25, 0.125)
    ]

    assert coarse[0] < 0.0
    assert coarse[1] < 0.0
    assert coarse[2] < 1e-6
    assert middle[2] < coarse[2]
    assert fine[2] < middle[2]
    assert np.isclose(fine[0], fine[1], rtol=1e-6, atol=1e-9)