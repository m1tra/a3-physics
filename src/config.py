from dataclasses import dataclass

@dataclass
class SimulationParams:
    mass: float = 19.96
    small_radius: float = 0.0625
    outer_radius: float = 0.145
    mass_centre_height: float = 0.055
    inertia: float = 0.21
    mu0: float = 0.012
    beta: float = 0.2
    gamma: float = 0.3
    u_ref: float = 1.0
    u_s: float = 1e-3
    atol: float = 1e-8
    rtol: float = 1e-6
    dt_initial: float = 1e-3
    dt_max: float = 0.05
    stop_velocity: float = 1e-4
    g: float = 9.8
    
    sweep_start: float = 50   
    sweep_end: float = 100
    sweep_reduction: float = 0.20