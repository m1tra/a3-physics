import numpy as np


def distance_between(state1, state2):
    r1 = np.array([state1[0], state1[1]])
    r2 = np.array([state2[0], state2[1]])

    return np.linalg.norm(r1 - r2)


def collision_function(state1, state2, radius):
    return distance_between(state1, state2) - 2.0 * radius


def has_collision(state1, state2, radius):
    return collision_function(state1, state2, radius) <= 0.0


def find_collision_time(
    state1,
    state2,
    t,
    dt,
    radius,
    advance1,
    advance2,
    n_samples=16,
    tolerance=1e-9,
):
    def states_at(tau):
        s1 = advance1(state1, t, tau)
        s2 = advance2(state2, t, tau)
        return s1, s2

    def gap(tau):
        s1, s2 = states_at(tau)
        return collision_function(s1, s2, radius)

    g0 = gap(0.0)

    if g0 <= 0:
        return None

    times = np.linspace(0.0, dt, n_samples + 1)

    left = None
    right = None

    previous_time = times[0]
    previous_gap = g0

    for current_time in times[1:]:
        current_gap = gap(current_time)

        if previous_gap > 0 and current_gap <= 0:
            left = previous_time
            right = current_time
            break

        previous_time = current_time
        previous_gap = current_gap

    if left is None:
        return None

    while right - left > tolerance:
        middle = 0.5 * (left + right)

        if gap(middle) > 0:
            left = middle
        else:
            right = middle

    collision_time = 0.5 * (left + right)

    s1, s2 = states_at(collision_time)

    return (
        collision_time,
        s1,
        s2,
    )


def collision_timestep_limit(
    state1,
    state2,
    radius,
    dt_max,
    alpha=0.25,
):
    v1 = np.array([state1[2], state1[3]])
    v2 = np.array([state2[2], state2[3]])

    relative_speed = np.linalg.norm(v1 - v2)

    if relative_speed < 1e-12:
        return dt_max

    dt_collision = alpha * radius / relative_speed

    return min(dt_max, dt_collision)


def cross2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def apply_collision(
    state1,
    state2,
    mass1,
    mass2,
    inertia1,
    inertia2,
    radius,
    restitution,
    mu_hit,
):
    s1 = state1.copy()
    s2 = state2.copy()

    r1 = s1[:2]
    r2 = s2[:2]

    v1 = s1[2:4]
    v2 = s2[2:4]

    n = (r2 - r1) / np.linalg.norm(r2 - r1)
    tangent = np.array([-n[1], n[0]])

    arm1 = radius * n
    arm2 = -radius * n

    vc1 = v1 + s1[5] * np.array([-arm1[1], arm1[0]])
    vc2 = v2 + s2[5] * np.array([-arm2[1], arm2[0]])

    relative_velocity = vc1 - vc2

    vn = np.dot(relative_velocity, n)
    vt = np.dot(relative_velocity, tangent)

    if vn <= 0:
        return s1, s2

    normal_impulse = (
        (1.0 + restitution) * vn
        / (1.0 / mass1 + 1.0 / mass2)
    )

    tangential_effective_mass = (
        1.0 / mass1
        + 1.0 / mass2
        + radius**2 / inertia1
        + radius**2 / inertia2
    )

    tangential_impulse = vt / tangential_effective_mass

    tangential_impulse = np.clip(
        tangential_impulse,
        -mu_hit * normal_impulse,
        mu_hit * normal_impulse,
    )

    impulse1 = (
        -normal_impulse * n
        - tangential_impulse * tangent
    )

    impulse2 = -impulse1

    s1[2:4] += impulse1 / mass1
    s2[2:4] += impulse2 / mass2

    s1[5] += cross2d(arm1, impulse1) / inertia1
    s2[5] += cross2d(arm2, impulse2) / inertia2

    return s1, s2
