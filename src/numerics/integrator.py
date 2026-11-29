import numpy as np

def rk4_step(func, t: float, y: np.ndarray, h: float) -> np.ndarray:
    k1 = func(t, y)
    k2 = func(t + h/2.0, y + h/2.0 * k1)
    k3 = func(t + h/2.0, y + h/2.0 * k2)
    k4 = func(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def integrate_adaptive_rk4(func, y0: np.ndarray, t0: float, t_end: float, 
                           h_init: float, tol: float, 
                           h_min: float = 1e-8, h_max: float = 0.1,
                           stop_criterion=None):
    t = t0
    y = np.array(y0, dtype=float)
    h = h_init
    
    t_history = [t]
    y_history = [y.copy()]
    
    while t < t_end:
        if stop_criterion is not None and stop_criterion(y, t):
            print(f"[Интегратор] Сработал критерий остановки при t = {t:.4f}")
            break

        if t + h > t_end:
            h = t_end - t
            
        y_full = rk4_step(func, t, y, h)
        
        y_half = rk4_step(func, t, y, h/2.0)
        y_half_full = rk4_step(func, t + h/2.0, y_half, h/2.0)
 
        error_est = np.linalg.norm(y_full - y_half_full)
        
        if error_est < tol or h <= h_min:
            y = y_half_full
            t += h
            t_history.append(t)
            y_history.append(y.copy())
            
            if error_est < tol * 1e-4:
                h = min(h * 2.0, h_max)
        else:
            h = max(h * 0.5, h_min)

    return np.array(t_history), np.array(y_history)