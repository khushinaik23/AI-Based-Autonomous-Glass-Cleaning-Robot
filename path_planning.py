import matplotlib.pyplot as plt


# Glass dimensions
width = 10
height = 6

# Robot starting position
robot_x = 0
robot_y = 0

# Store robot path
path_x = []
path_y = []

# Distance between each horizontal path
step = 1


# Create zig-zag path
for y in range(0, height + 1, step):

    if y % 2 == 0:
        # Move left to right
        for x in range(0, width + 1):
            path_x.append(x)
            path_y.append(y)

    else:
        # Move right to left
        for x in range(width, -1, -1):
            path_x.append(x)
            path_y.append(y)


# Display glass and robot path
plt.figure(figsize=(10, 6))

plt.plot(path_x, path_y, marker="o")

plt.xlim(0, width)
plt.ylim(0, height)

plt.xlabel("Glass Width")
plt.ylabel("Glass Height")

plt.title("Autonomous Glass Cleaning Robot - Planned Path")

plt.grid(True)

plt.show()