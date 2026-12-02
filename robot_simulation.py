import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Glass dimensions
width = 10
height = 6

# Create robot path
path_x = []
path_y = []

step = 1

# Generate zig-zag path
for y in range(0, height + 1, step):

    if y % 2 == 0:
        # Move from left to right
        for x in range(0, width + 1):
            path_x.append(x)
            path_y.append(y)

    else:
        # Move from right to left
        for x in range(width, -1, -1):
            path_x.append(x)
            path_y.append(y)


# Create the glass figure
fig, ax = plt.subplots(figsize=(10, 6))

ax.set_xlim(0, width)
ax.set_ylim(0, height)

ax.set_xlabel("Glass Width")
ax.set_ylabel("Glass Height")

ax.set_title("AI-Based Autonomous Glass Cleaning Robot")

ax.grid(True)


# Show planned cleaning path
ax.plot(
    path_x,
    path_y,
    "--",
    alpha=0.3,
    label="Planned Cleaning Path"
)


# Create robot
robot, = ax.plot(
    [],
    [],
    "o",
    markersize=14,
    label="Cleaning Robot"
)


# Animation function
def update(frame):

    robot.set_data(
        [path_x[frame]],
        [path_y[frame]]
    )

    return robot,


# Create animation
animation = FuncAnimation(
    fig,
    update,
    frames=len(path_x),
    interval=100,
    repeat=False
)


ax.legend()

plt.show()