from dataclasses import dataclass

@dataclass
class StoneParams:
    mass: float = 19.96
    ring_radius: float = 0.0625
    outer_radius: float = 0.145
    height_cm: float = 0.055
    inertia: float = 0.21
    mu0: float = 0.012
    beta: float = 0.2
    gamma: float = 0.3
    u_ref: float = 1.0
    u_s: float = 1e-3
    
@dataclass
class SimulationParams:
    atol: float = 1e-8
    rtol: float = 1e-6
    dt_initial: float = 1e-3
    dt_max: float = 0.05
    stop_velocity: float = 1e-4