import matplotlib.pyplot as plt
import numpy as np


def plot_trajectory_parameters(trajectory):
    speed = np.sqrt(
        trajectory.vx**2 + trajectory.vy**2
    )

    lateral = trajectory.y - trajectory.y[0]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 10),
        sharex=True
    )

    axes[0].plot(trajectory.t, speed)
    axes[0].set_ylabel("Speed v [m/s]")
    axes[0].grid()

    axes[1].plot(trajectory.t, trajectory.omega)
    axes[1].set_ylabel("Angular velocity ω [rad/s]")
    axes[1].grid()

    axes[2].plot(trajectory.t, lateral)
    axes[2].set_ylabel("Lateral displacement [m]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid()

    fig.suptitle("Stone motion parameters")
    fig.tight_layout()

    return fig, axes