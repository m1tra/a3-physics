import numpy as np

def rk4_step(func, state: np.ndarray, step: float) -> np.ndarray:
    k1 = func(state)
    k2 = func(state + step/2.0 * k1)
    k3 = func(state + step/2.0 * k2)
    k4 = func(state + step * k3)
    return state + (step / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def integrate_adaptive_rk4(func, state_init: np.ndarray, time_start: float, time_end: float, 
                           step_init: float, tol: float, 
                           step_min: float = 1e-8, step_max: float = 0.1,
                           stop_criterion=None):
    time = time_start
    state = np.array(state_init, dtype=float)
    step = step_init
    
    t_history = [time]
    state_history = [state.copy()]
    
    while time < time_end:
        if stop_criterion is not None and stop_criterion(state):
            print(f"Stop criterion at t = {time:.4f}")
            break

        if time + step > time_end:
            step = time_end - time
            
        state_full_step = rk4_step(func, state, step)
        
        state_half_step = rk4_step(func, state, step/2.0)
        state_full_step_via_half = rk4_step(func, state_half_step, step/2.0)
 
        error_est = np.linalg.norm(state_full_step - state_full_step_via_half)
        
        if error_est < tol or step <= step_min:
            state = state_full_step_via_half
            time += step
            t_history.append(time)
            state_history.append(state.copy())
            
            if error_est < tol * 1e-4: # if error is too small
                step = min(step * 2.0, step_max) # increase the step
        else:
            step = max(step * 0.5, step_min)

    return np.array(t_history), np.array(state_history)