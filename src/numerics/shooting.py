import numpy as np

def calculate_jacobian(func, q, eps=1e-5):
    n = len(q)
    J = np.zeros((n, n))

    for j in range(n):
        dq = np.zeros(n)
        dq[j] = eps

        f_plus = func(q + dq)
        f_minus = func(q - dq)

        J[:, j] = (f_plus - f_minus) / (2 * eps)

    return J


def newton_method(func, q0, tol=1e-5, max_iter=30):
    q = np.array(q0, dtype=float)

    for iteration in range(max_iter):
        F = func(q)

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

            if np.linalg.norm(func(q_new)) < old_error:
                break

            alpha *= 0.5

        if alpha <= 1e-4:
            raise RuntimeError("Newton method did not converge")

        q = q_new

    raise RuntimeError("Maximum number of iterations reached")