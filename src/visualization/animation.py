import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from simulation.single_stone import Trajectory

from visualization.rink import setup_rink


def animate_trajectory(
    trajectory : Trajectory,
    stone_radius,
    house_center,
    house_radius,
    x_limits,
    y_limits,
    interval=20
):
    fig, (ax_rink, ax_path) = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    setup_rink(
        ax_rink,
        x_limits,
        y_limits,
        house_center,
        house_radius
    )

    ax_path.set_title("Stone trajectory")
    ax_path.set_xlabel("x [m]")
    ax_path.set_ylabel("y [m]")
    ax_path.set_aspect("equal")
    ax_path.grid()

    ax_path.plot(
        trajectory.x,
        trajectory.y,
        "--",
        color="grey",
        label="Trajectory"
    )

    ax_path.legend()

    stone = Circle(
        (trajectory.x[0], trajectory.y[0]),
        stone_radius,
        color="orange",
        ec="black",
        zorder=5
    )

    ax_rink.add_patch(stone)

    marker, = ax_path.plot(
        [],
        [],
        "ro",
        markersize=7
    )

    def update(i):
        position = (
            trajectory.x[i],
            trajectory.y[i]
        )

        stone.center = position

        marker.set_data(
            [position[0]],
            [position[1]]
        )

        return stone, marker

    animation = FuncAnimation(
        fig,
        update,
        frames=len(trajectory.time),
        interval=interval,
        blit=True
    )

    plt.tight_layout()
    return fig, animation