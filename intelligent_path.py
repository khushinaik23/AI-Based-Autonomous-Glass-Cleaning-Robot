import matplotlib.pyplot as plt


# -----------------------------
# GLASS DIMENSIONS
# -----------------------------

width = 10
height = 6


# -----------------------------
# OBSTACLE
# -----------------------------

obstacle_x1 = 4
obstacle_x2 = 6

obstacle_y1 = 2
obstacle_y2 = 4


# -----------------------------
# CREATE INTELLIGENT PATH
# -----------------------------

path_x = []
path_y = []


for y in range(0, height + 1):

    # Change direction on every row
    if y % 2 == 0:
        x_values = range(0, width + 1)
    else:
        x_values = range(width, -1, -1)


    for x in x_values:

        # Check whether point is inside obstacle
        inside_obstacle = (
            obstacle_x1 <= x <= obstacle_x2
            and
            obstacle_y1 <= y <= obstacle_y2
        )


        # Only add safe points
        if not inside_obstacle:

            path_x.append(x)
            path_y.append(y)


# -----------------------------
# DISPLAY RESULT
# -----------------------------

plt.figure(figsize=(10, 6))


# Robot path
plt.plot(
    path_x,
    path_y,
    marker="o",
    markersize=3,
    label="Robot Cleaning Path"
)


# Obstacle
obstacle = plt.Rectangle(
    (obstacle_x1, obstacle_y1),
    obstacle_x2 - obstacle_x1,
    obstacle_y2 - obstacle_y1,
    fill=True,
    label="Obstacle"
)

plt.gca().add_patch(obstacle)


# Starting point
plt.scatter(
    path_x[0],
    path_y[0],
    s=100,
    label="Start"
)


# Ending point
plt.scatter(
    path_x[-1],
    path_y[-1],
    s=100,
    label="End"
)


# Labels
plt.xlabel("Glass Width")
plt.ylabel("Glass Height")

plt.title(
    "Intelligent Path Planning for Glass Cleaning Robot"
)

plt.xlim(0, width)
plt.ylim(0, height)

plt.grid(True)

plt.legend()

plt.show()