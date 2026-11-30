import numpy as np


def distance_between(state1, state2):
    r1 = np.asarray(state1[:2], dtype=float)
    r2 = np.asarray(state2[:2], dtype=float)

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
    """Find the first contact time within a step, including pass-throughs.

    ``advance1`` and ``advance2`` must return each stone's state after
    ``tau`` seconds from the state at time ``t``. The first-contact bracket
    is found by minimizing the gap within each sampled subinterval, then
    refined with bisection.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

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

    times = np.linspace(0.0, dt, 2 * n_samples + 1)
    gaps = np.array([gap(sample_time) for sample_time in times])

    def refine_contact(left, right):
        while right - left > tolerance:
            middle = 0.5 * (left + right)
            if gap(middle) > 0:
                left = middle
            else:
                right = middle
        collision_time = 0.5 * (left + right)
        s1, s2 = states_at(collision_time)
        return collision_time, s1, s2

    # Sampled sign changes give a direct, cheap bracket for first contact.
    for index in range(1, len(times)):
        if gaps[index] <= 0:
            return refine_contact(times[index - 1], times[index])

    # For nearly straight motion, the relative-velocity projection finds a
    # narrow pass-through even when no uniform sample lands inside the impact.
    relative_position = np.asarray(state2[:2]) - np.asarray(state1[:2])
    relative_velocity = np.asarray(state2[2:4]) - np.asarray(state1[2:4])
    relative_speed_squared = float(np.dot(relative_velocity, relative_velocity))
    if relative_speed_squared > 0:
        closest_time = float(np.clip(
            -np.dot(relative_position, relative_velocity) / relative_speed_squared,
            0.0,
            dt,
        ))
        if closest_time > 0 and gap(closest_time) <= 0:
            return refine_contact(0.0, closest_time)

    local_minima = [
        index
        for index in range(1, len(times) - 1)
        if gaps[index] <= gaps[index - 1] and gaps[index] <= gaps[index + 1]
    ]
    golden_ratio = (np.sqrt(5.0) - 1.0) / 2.0

    for index in local_minima:
        left = times[index - 1]
        right = times[index + 1]
        x1 = right - golden_ratio * (right - left)
        x2 = left + golden_ratio * (right - left)
        f1 = gap(x1)
        f2 = gap(x2)

        while right - left > tolerance:
            if f1 <= f2:
                right = x2
                x2 = x1
                f2 = f1
                x1 = right - golden_ratio * (right - left)
                f1 = gap(x1)
            else:
                left = x1
                x1 = x2
                f1 = f2
                x2 = left + golden_ratio * (right - left)
                f2 = gap(x2)

        minimum_time = 0.5 * (left + right)
        if gap(minimum_time) > 0:
            continue

        bracket_left = times[index - 1]
        bracket_right = minimum_time
        if gap(bracket_left) <= 0:
            continue
        return refine_contact(bracket_left, bracket_right)

    return None


def collision_timestep_limit(
    state1,
    state2,
    radius,
    dt_max,
    alpha=0.25,
):
    """Limit a step so relative motion is at most ``alpha * radius``."""
    if radius <= 0:
        raise ValueError("radius must be positive")
    if dt_max <= 0:
        raise ValueError("dt_max must be positive")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in the interval (0, 1]")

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
    """Apply a frictional impact to two five-component stone states."""
    s1 = state1.copy()
    s2 = state2.copy()

    if s1.shape[0] < 5 or s2.shape[0] < 5:
        raise ValueError("stone states must contain [x, y, vx, vy, omega]")
    if mass1 <= 0 or mass2 <= 0 or inertia1 <= 0 or inertia2 <= 0:
        raise ValueError("masses and moments of inertia must be positive")
    if radius <= 0 or restitution < 0 or mu_hit < 0:
        raise ValueError("radius, restitution, and mu_hit must be non-negative")

    r1 = s1[:2]
    r2 = s2[:2]

    v1 = s1[2:4]
    v2 = s2[2:4]

    center_distance = np.linalg.norm(r2 - r1)
    if center_distance == 0:
        raise ValueError("collision normal is undefined for coincident centers")
    n = (r2 - r1) / center_distance
    tangent = np.array([-n[1], n[0]])

    arm1 = radius * n
    arm2 = -radius * n

    vc1 = v1 + s1[4] * np.array([-arm1[1], arm1[0]])
    vc2 = v2 + s2[4] * np.array([-arm2[1], arm2[0]])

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

    s1[4] += cross2d(arm1, impulse1) / inertia1
    s2[4] += cross2d(arm2, impulse2) / inertia2

    return s1, s2
