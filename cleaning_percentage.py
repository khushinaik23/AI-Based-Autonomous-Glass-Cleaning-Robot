import matplotlib.pyplot as plt

width = 10
height = 6



obstacle_x1 = 4
obstacle_x2 = 6

obstacle_y1 = 2
obstacle_y2 = 4


path_x = []
path_y = []

total_points = 0
cleaned_points = 0


for y in range(0, height + 1):

    if y % 2 == 0:
        x_values = range(0, width + 1)
    else:
        x_values = range(width, -1, -1)


    for x in x_values:

        # Count every glass point
        total_points += 1

        # Check obstacle
        inside_obstacle = (
            obstacle_x1 <= x <= obstacle_x2
            and
            obstacle_y1 <= y <= obstacle_y2
        )

        # Robot can clean only safe points
        if not inside_obstacle:

            path_x.append(x)
            path_y.append(y)

            cleaned_points += 1


# -----------------------------
# CALCULATE CLEANING PERCENTAGE
# -----------------------------

cleaning_percentage = (
    cleaned_points / total_points
) * 100


# -----------------------------
# DISPLAY RESULT
# -----------------------------

print("--------------------------------")
print("GLASS CLEANING RESULT")
print("--------------------------------")

print("Total glass points :", total_points)

print("Cleaned points     :", cleaned_points)

print(
    "Cleaning coverage  :",
    round(cleaning_percentage, 2),
    "%"
)

print("--------------------------------")


# -----------------------------
# DISPLAY PATH
# -----------------------------

plt.figure(figsize=(10, 6))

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


plt.xlabel("Glass Width")

plt.ylabel("Glass Height")

plt.title(
    "Glass Cleaning Coverage"
)

plt.xlim(0, width)

plt.ylim(0, height)

plt.grid(True)

plt.show()