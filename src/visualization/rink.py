import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def draw_house(ax, center, house_radius):
    """Draw curling house."""
    cx, cy = center

    colors = ["white", "blue", "red", "white"]
    radii = [
        house_radius,
        0.75 * house_radius,
        0.50 * house_radius,
        0.25 * house_radius
    ]

    for radius, color in zip(radii, colors):
        ax.add_patch(
            Circle(
                (cx, cy),
                radius,
                color=color,
                ec="black"
            )
        )


def draw_stone(ax, position, radius, color="grey"):
    """Draw one curling stone."""
    ax.add_patch(
        Circle(
            position,
            radius,
            color=color,
            ec="black",
            zorder=5
        )
    )


def setup_rink(ax, x_limits, y_limits, house_center, house_radius):
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_aspect("equal")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Curling rink")

    ax.grid(alpha=0.2)

    draw_house(ax, house_center, house_radius)