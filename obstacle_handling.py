import matplotlib.pyplot as plt


# Glass dimensions
width = 10
height = 6


# Obstacle position
obstacle_x1 = 4
obstacle_x2 = 6
obstacle_y1 = 2
obstacle_y2 = 4


# Store robot path
path_x = []
path_y = []


# Generate path
for y in range(0, height + 1):

    if y % 2 == 0:

        # Left to right
        for x in range(0, width + 1):

            # Skip obstacle
            if not (
                obstacle_x1 <= x <= obstacle_x2
                and obstacle_y1 <= y <= obstacle_y2
            ):
                path_x.append(x)
                path_y.append(y)

    else:

        # Right to left
        for x in range(width, -1, -1):

            # Skip obstacle
            if not (
                obstacle_x1 <= x <= obstacle_x2
                and obstacle_y1 <= y <= obstacle_y2
            ):
                path_x.append(x)
                path_y.append(y)


# Create graph
plt.figure(figsize=(10, 6))


# Draw robot path
plt.plot(
    path_x,
    path_y,
    marker="o",
    markersize=3
)


# Draw obstacle
obstacle = plt.Rectangle(
    (obstacle_x1, obstacle_y1),
    obstacle_x2 - obstacle_x1,
    obstacle_y2 - obstacle_y1,
    fill=True
)

plt.gca().add_patch(obstacle)


# Labels
plt.xlabel("Glass Width")
plt.ylabel("Glass Height")

plt.title("Obstacle Avoidance - Glass Cleaning Robot")

plt.xlim(0, width)
plt.ylim(0, height)

plt.grid(True)

plt.show()