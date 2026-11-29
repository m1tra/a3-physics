import matplotlib.pyplot as plt
import numpy as np

from simulation.single_stone import Trajectory

def plot_trajectory_parameters(trajectory: Trajectory):
    speed = np.sqrt(
        trajectory.speed_x**2 + trajectory.speed_y**2
    )

    lateral = trajectory.y - trajectory.y[0]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 10),
        sharex=True
    )

    axes[0].plot(trajectory.time, speed)
    axes[0].set_ylabel("Speed v [m/s]")
    axes[0].grid()

    axes[1].plot(trajectory.time, trajectory.omega)
    axes[1].set_ylabel("Angular velocity ω [rad/s]")
    axes[1].grid()

    axes[2].plot(trajectory.time, lateral)
    axes[2].set_ylabel("Lateral displacement [m]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid()

    fig.suptitle("Stone motion parameters")
    fig.tight_layout()

    return fig, axes