
import numpy as np
from numpy.typing import NDArray

from config import SimulationParams

Vector = NDArray[np.float64]


class Model:
    def __init__(
        self,
        mass_centre_velocity: Vector,
        ang_speed: float,
        params: SimulationParams,
        distance: float
    ):
        self.params = params

        self.mass = params.mass
        self.small_radius = params.small_radius
        self.mass_centre_height = params.mass_centre_height
        
        self.distance = distance

        self.mass_centre_velocity = np.asarray(
            mass_centre_velocity, dtype=float
        )
        self.ang_speed = ang_speed
        
        
    def get_effective_mu0(self) -> float:
        p = self.params
        if p.sweep_start <= self.distance <= p.sweep_end:
            return p.mu0 * (1.0 - p.sweep_reduction)
        return p.mu0

    def velocity_local(self, phi: float) -> Vector:
        e_tau = np.array([-np.sin(phi), np.cos(phi)])

        rotation_velocity = (
            self.ang_speed * self.small_radius * e_tau
        )

        return self.mass_centre_velocity + rotation_velocity

    def pressure_local(self, phi: float) -> float:
        p = (
            self.mass * self.params.g
            / (2 * np.pi * self.small_radius)
        )

        modifier = (
            1
            + 2 * self.get_effective_mu0()
            * self.mass_centre_height
            / self.small_radius
            * np.cos(phi)
        )

        return p * modifier

    def mu_local(self, phi: float, point_velocity: Vector) -> float:
        u = np.linalg.norm(point_velocity)
        p = self.params

        speed_factor = (
            p.u_ref / (u + p.u_s)
        ) ** p.gamma

        asymmetry_factor = 1 - p.beta * np.cos(phi)

        return self.get_effective_mu0() * speed_factor * asymmetry_factor

    def normalized_velocity_local(self, u_vec: Vector) -> Vector:
        u_s = self.params.u_s

        denominator = np.sqrt(
            np.dot(u_vec, u_vec) + u_s**2
        )

        return u_vec / denominator

    def calculate_friction(
        self,
        quadrature_method,
        n_steps: int,
    ) -> tuple[Vector, float]:

        def local_force_density(phi: float) -> Vector:
            u_vec = self.velocity_local(phi)
            u_hat = self.normalized_velocity_local(u_vec)

            mu = self.mu_local(phi, u_vec)
            pressure = self.pressure_local(phi)

            return (
                -mu * pressure * u_hat * self.small_radius
            )

        def local_torque_density(phi: float) -> float:
            u_vec = self.velocity_local(phi)
            u_hat = self.normalized_velocity_local(u_vec)

            mu = self.mu_local(phi, u_vec)
            pressure = self.pressure_local(phi)

            e_tau = np.array([
                -np.sin(phi),
                np.cos(phi)
            ])

            return (
                -mu * pressure
                * np.dot(e_tau, u_hat)
                * self.small_radius**2
            )

        Fx = quadrature_method(
            lambda phi: local_force_density(phi)[0],
            0, 2 * np.pi, n_steps
        )

        Fy = quadrature_method(
            lambda phi: local_force_density(phi)[1],
            0, 2 * np.pi, n_steps
        )

        Mz = quadrature_method(
            local_torque_density,
            0, 2 * np.pi, n_steps
        )

        return np.array([Fx, Fy]), Mz
