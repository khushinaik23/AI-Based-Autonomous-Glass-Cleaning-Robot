import cv2
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import tensorflow as tf
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "Project_Results")

sys.path.insert(0, RESULTS_DIR)

from confusion_matrix_visualization import show_confusion_matrix
# --------------------------------
# 1. LOAD GLASS IMAGE
# --------------------------------
image_path = "images/glass.jpeg"
image = cv2.imread(image_path)
if image is None:
    print("Error: Glass image not found!")
    print("Check that images/glass.jpeg exists.")
    exit()
original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# --------------------------------
# CNN CLEAN / DIRTY CLASSIFICATION
# --------------------------------

print("\nLoading CNN Model...")

model = tf.keras.models.load_model(
    "glass_clean_dirty_cnn.keras"
)

print("CNN Model Loaded Successfully!")

# Resize image for CNN
cnn_image = cv2.resize(image, (128, 128))

# Convert BGR to RGB
cnn_image = cv2.cvtColor(
    cnn_image,
    cv2.COLOR_BGR2RGB
)

# Prepare image for prediction
cnn_image = np.expand_dims(cnn_image, axis=0)


# Predict clean or dirty
prediction = model.predict(cnn_image, verbose=0)
prediction_score = float(prediction[0][0])

print("\n========== CNN RESULTS ==========")
print("Prediction Score:", prediction_score)

if prediction_score >= 0.5:
    print("CNN Result: DIRTY GLASS")
else:
    print("CNN Result: CLEAN GLASS")

print("=================================")
# --------------------------------
# 2. DETECT DIRTY AREAS
# --------------------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
_, threshold = cv2.threshold(
    blurred, 100, 255, cv2.THRESH_BINARY_INV
)
contours, _ = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
dirty_regions = []
def image_to_robot_coordinates(x, y, image_width, image_height):
    robot_x = round((x / image_width) * width)
    robot_y = round((y / image_height) * height)
    robot_x = max(0, min(width, robot_x))
    robot_y = max(0, min(height, robot_y))
    return robot_x, robot_y
detected_image = original_image.copy()
for contour in contours:
    area = cv2.contourArea(contour)
    if 100 < area < 5000:
        x, y, w, h = cv2.boundingRect(contour)
        dirty_regions.append((x, y, w, h))
        cv2.rectangle(
            detected_image,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )
# --------------------------------
# 3. GLASS DIMENSIONS
# --------------------------------
width = 10
height = 6
# --------------------------------
# 4. OBSTACLE DETAILS
# --------------------------------
obstacle_x1 = 4
obstacle_x2 = 6
obstacle_y1 = 2
obstacle_y2 = 4
# --------------------------------
# 5. INTELLIGENT PATH PLANNING
# --------------------------------
from collections import deque
# Store the robot's safe path
path_x = []
path_y = []
# Count all grid positions
total_points = 0
cleaned_points = 0
# Store all safe grid positions in serpentine order
safe_targets = []
for y in range(height + 1):
    # Move left to right on even rows
    if y % 2 == 0:
        x_values = range(width + 1)
    # Move right to left on odd rows
    else:
        x_values = range(width, -1, -1)
    for x in x_values:
        total_points += 1
        # Check whether the position is inside the obstacle
        inside_obstacle = (
            obstacle_x1 <= x <= obstacle_x2
            and obstacle_y1 <= y <= obstacle_y2
        )
        # Store only safe positions
        if not inside_obstacle:
            safe_targets.append((x, y))
            cleaned_points += 1
# Find a safe route between two grid positions
def find_safe_route(start, goal):
    queue = deque([[start]])
    visited = {start}
    while queue:
        route = queue.popleft()
        current = route[-1]
        # Return the route when the target is reached
        if current == goal:
            return route
        # Check the four neighbouring positions
        neighbours = [
            (current[0] + 1, current[1]),
            (current[0] - 1, current[1]),
            (current[0], current[1] + 1),
            (current[0], current[1] - 1)
        ]
        for next_position in neighbours:
            x, y = next_position
            # Check grid boundaries
            inside_grid = (
                0 <= x <= width
                and 0 <= y <= height
            )
            # Check obstacle boundaries
            inside_obstacle = (
                obstacle_x1 <= x <= obstacle_x2
                and obstacle_y1 <= y <= obstacle_y2
            )
            # Add only safe, unvisited positions
            if (
                inside_grid
                and not inside_obstacle
                and next_position not in visited
            ):
                visited.add(next_position)
                queue.append(route + [next_position])
    return []
# Connect all safe targets without crossing the obstacle
for target in safe_targets:
    # Start the robot at the first target
    if not path_x:
        path_x.append(target[0])
        path_y.append(target[1])
        continue
    current_position = (path_x[-1], path_y[-1])
    # Find a continuous route to the next target
    route = find_safe_route(current_position, target)
    # Add the route without duplicating the current position
    for x, y in route[1:]:
        path_x.append(x)
        path_y.append(y)
# Verify that every movement is continuous
safe_movements = True
for i in range(1, len(path_x)):
    previous = (path_x[i - 1], path_y[i - 1])
    current = (path_x[i], path_y[i])
    distance = (
        abs(current[0] - previous[0])
        + abs(current[1] - previous[1])
    )
    if distance != 1:
        safe_movements = False
        print("Movement issue detected:", previous, "to", current)
# Display the results
print("\nIntelligent path planning completed!")
print("Total glass grid points:", total_points)
print("Unique safe positions:", cleaned_points)
print("Robot movement positions:", len(path_x))
print("Movements are continuous:", safe_movements)
# --------------------------------
# 6. CLEANING COVERAGE
# --------------------------------
cleaning_percentage = (
    cleaned_points / total_points
) * 100
print("\n------------------------------")
print("GLASS CLEANING ROBOT RESULTS")
print("------------------------------")
print("Total glass points :", total_points)
print("Safe points covered:", cleaned_points)
print(
    "Cleaning coverage  :",
    round(cleaning_percentage, 2),
    "%"
)
print("------------------------------")
# --------------------------------
# 7. DISPLAY IMAGE RESULTS
# --------------------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Glass Image")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(detected_image)
plt.title("Detected Potential Dirty Areas")
plt.axis("off")
plt.tight_layout()
# Save image-processing results
plt.savefig(
    "glass_detection_results.png",
    dpi=300,
    bbox_inches="tight"
)
cv2.imwrite(
    "detected_dirty_areas.png",
    cv2.cvtColor(detected_image, cv2.COLOR_RGB2BGR)
)
print("Image results saved successfully!")
print("\nDetected Potential Dirty Regions:")

for index, region in enumerate(dirty_regions, start=1):
    print(f"Region {index}: {region}")

print("Total regions detected:", len(dirty_regions))
# Map detected dirty regions to robot grid coordinates
image_height, image_width = image.shape[:2]
dirty_grid_points = []

for x, y, w, h in dirty_regions:
    center_x = x + w // 2
    center_y = y + h // 2

    robot_x, robot_y = image_to_robot_coordinates(
        center_x, center_y, image_width, image_height
    )

    inside_obstacle = (
        obstacle_x1 <= robot_x <= obstacle_x2
        and obstacle_y1 <= robot_y <= obstacle_y2
    )

    if not inside_obstacle:
        dirty_grid_points.append((robot_x, robot_y))

#Remove duplicate dirty locations

dirty_grid_points = sorted(set(dirty_grid_points))

print("\nUnique potential dirty locations on robot grid:")

for point in dirty_grid_points:
  print(point)

print("Total unique dirty locations:", len(dirty_grid_points))

# --------------------------------
# 7.5. INTELLIGENT PATH PLANNING
# --------------------------------

# Store the original robot path
planned_path = list(zip(path_x, path_y))

# Find dirty locations that exist in the safe path
remaining_dirty = [
    point for point in dirty_grid_points
    if point in planned_path
]

# Store the starting position
current_position = planned_path[0]

# Store prioritized dirty locations
optimized_dirty_order = []

# Visit the nearest dirty location first
while remaining_dirty:

    # Find the nearest dirty location
    nearest_point = min(
        remaining_dirty,
        key=lambda point: (
            (point[0] - current_position[0]) ** 2
            + (point[1] - current_position[1]) ** 2
        )
    )

    # Add the location to the prioritized list
    optimized_dirty_order.append(nearest_point)

    # Remove the visited location
    remaining_dirty.remove(nearest_point)

    # Update the current position
    current_position = nearest_point

# Display path planning results
print("\nIntelligent path planning completed!")
print("Total planned positions:", len(path_x))
print(
    "Unique dirty locations prioritized:",
    len(optimized_dirty_order)
)
print("Prioritized dirty locations:", optimized_dirty_order)
## --------------------------------
# 10. INTELLIGENT ROBOT MOVEMENT
# --------------------------------

# Store the original safe coverage path
coverage_path = list(zip(path_x, path_y))

# Start robot from the first safe position
current_position = coverage_path[0]

# Store the new intelligent movement path
optimized_path = [current_position]

# Find dirty locations that are reachable
remaining_dirty = [
    point for point in dirty_grid_points
    if point in coverage_path and point != current_position
]

# Visit nearest dirty location first
while remaining_dirty:

    nearest_point = min(
        remaining_dirty,
        key=lambda point: (
            (point[0] - current_position[0]) ** 2
            + (point[1] - current_position[1]) ** 2
        )
    )

    # Find a safe route to the dirty location
    route = find_safe_route(
        current_position,
        nearest_point
    )

    # Add route to robot movement
    if route:
        optimized_path.extend(route[1:])
        current_position = nearest_point

    remaining_dirty.remove(nearest_point)

# Continue cleaning all remaining safe positions
for target in coverage_path:

    if target not in optimized_path:

        route = find_safe_route(
            current_position,
            target
        )

        if route:
            optimized_path.extend(route[1:])
            current_position = target

# Replace animation path with optimized path
path_x = [point[0] for point in optimized_path]
path_y = [point[1] for point in optimized_path]
# VERIFY DIRTY LOCATION COVERAGE

print("\n========== DIRTY LOCATION VERIFICATION ==========")

for point in dirty_grid_points:
    if point in optimized_path:
        print(point, " - INCLUDED IN ROBOT PATH")
    else:
        print(point, " - MISSING FROM ROBOT PATH")

print("Dirty locations in path:",
      len(set(dirty_grid_points) & set(optimized_path)))

print("=================================================")

print("\nIntelligent Robot Movement Completed!")
print("Optimized movement positions:", len(path_x))
print("Dirty locations prioritized:", len(dirty_grid_points))
print("Robot path successfully updated!")
# --------------------------------
# 8. ANIMATE ROBOT MOVEMENT
# --------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(0, width)
ax.set_ylim(0, height)
ax.set_xlabel("Glass Width")
ax.set_ylabel("Glass Height")
ax.set_title("AI-Based Glass Cleaning Robot Simulation")
ax.set_xticks(range(width + 1))
ax.set_yticks(range(height + 1))
ax.grid(True)
# Draw the obstacle
obstacle = plt.Rectangle(
    (obstacle_x1, obstacle_y1),
    obstacle_x2 - obstacle_x1,
    obstacle_y2 - obstacle_y1,
    color="gray",
    alpha=0.7,
    label="Obstacle"
)
ax.add_patch(obstacle)
# Draw the planned path
ax.plot(
    path_x,
    path_y,
    "b--",
    alpha=0.5,
    label="Planned Path"
)
# Create the robot marker
robot, = ax.plot(
    [],
    [],
    "ro",
    markersize=10,
    label="Cleaning Robot"
)
# Create the completed path
cleaned_path, = ax.plot(
    [],
    [],
    "g-",
    linewidth=2,
    label="Completed Path"
)
# Display dirty locations
# Display dirty locations
dirty_scatter = None
if dirty_grid_points:
    dirty_x = [point[0] for point in dirty_grid_points]
    dirty_y = [point[1] for point in dirty_grid_points]
    dirty_scatter = ax.scatter(
        dirty_x,
        dirty_y,
        color="orange",
        marker="x",
        s=100,
        label="Potential Dirty Locations"
    )
    # Show cleaned locations in green
cleaned_scatter = ax.scatter(
    [],
    [],
    color="green",
    marker="o",
    s=70,
    label="Cleaned Locations"
)
# Display information above the graph
dirty_count_text = ax.text(
    0.5, 1.18,
    f"Dirty Locations Visited: 0/{len(dirty_grid_points)}",
    transform=ax.transAxes,
    ha="center",
    fontsize=11
)
status_text = ax.text(
    0.5, 1.12,
    "Cleaning in Progress...",
    transform=ax.transAxes,
    ha="center",
    fontsize=11
)
progress_text = ax.text(
    0.5, 1.05,
    "Cleaning Progress: 0%",
    transform=ax.transAxes,
    ha="center",
    fontsize=11
)
position_text = ax.text(
    0.5, 1.23,
    "Robot Position: X=0, Y=0",
    transform=ax.transAxes,
    ha="center",
    fontsize=11
)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0))
plt.tight_layout()
# --------------------------------
# 14. TRACK CLEANED DIRTY LOCATIONS
# --------------------------------
# Store the dirty locations already visited
cleaned_dirty_locations = set()
# --------------------------------
# UPDATE ROBOT POSITION
# --------------------------------
cleaned_dirty_locations = set()
# --------------------------------
# UPDATE ROBOT POSITION
# --------------------------------
def update(frame):
    # Move the robot
    robot.set_data(
        [path_x[frame]],
        [path_y[frame]]
    )
    # Draw the completed route
    cleaned_path.set_data(
        path_x[:frame + 1],
        path_y[:frame + 1]
    )
    # Calculate movement progress
    progress = ((frame + 1) / len(path_x)) * 100
    # Get the current robot position
    current_position = (
        path_x[frame],
        path_y[frame]
    )
    # Count dirty locations visited
    if current_position in dirty_grid_points:
        cleaned_dirty_locations.add(current_position)
    # Update cleaned-location markers
    cleaned_x = [
        point[0] for point in cleaned_dirty_locations
    ]
    cleaned_y = [
        point[1] for point in cleaned_dirty_locations
    ]

    cleaned_scatter.set_offsets(
        np.column_stack((cleaned_x, cleaned_y))
        if cleaned_x
        else np.empty((0, 2))
    )
    # Update robot position text
    position_text.set_text(
        f"Robot Position: X={path_x[frame]}, Y={path_y[frame]}"
    )
    # Update progress text
    progress_text.set_text(
        f"Cleaning Progress: {progress:.1f}%"
    )
    # Update dirty-location counter
    dirty_count_text.set_text(
        f"Dirty Locations Visited: "
        f"{len(cleaned_dirty_locations)}/{len(dirty_grid_points)}"
    )
    # Update cleaning status
    if frame == len(path_x) - 1:
        status_text.set_text("Simulation Completed!")
    else:
        status_text.set_text("Robot Moving...")
    return (
        robot,
        cleaned_path,
        progress_text,
        status_text,
        position_text,
        dirty_count_text,
        cleaned_scatter
    )     
# --------------------------------
# 13. ROBOT SAFETY VERIFICATION
# --------------------------------
# Check whether the robot crosses the obstacle
obstacle_collision = False
for x, y in zip(path_x, path_y):
    if (
        obstacle_x1 <= x <= obstacle_x2
        and obstacle_y1 <= y <= obstacle_y2
    ):
        obstacle_collision = True
        print("Warning! Robot entered obstacle at:", (x, y))
# Check whether all robot positions stay inside the grid
inside_grid = all(
    0 <= x <= width and 0 <= y <= height
    for x, y in zip(path_x, path_y)
)
# Display safety results
print("\n========== ROBOT SAFETY CHECK ==========")
if obstacle_collision:
    print("Obstacle Avoidance: FAILED")
else:
    print("Obstacle Avoidance: PASSED")
if inside_grid:
    print("Grid Boundary Check: PASSED")
else:
    print("Grid Boundary Check: FAILED")
print("========================================")
# Save the robot simulation image
# --------------------------------
# START ROBOT ANIMATION
# --------------------------------
ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(path_x),
    interval=200,
    repeat=False,
    blit=False,
    cache_frame_data=False
)
print("Robot animation is starting!", flush=True)

plt.show(block=True)

fig.savefig(
    "robot_simulation_results.png",
    dpi=300,
    bbox_inches="tight"
)

print("Robot simulation image saved successfully!")
# --------------------------------
# FINAL ROBOT POSITION
# --------------------------------

final_x = path_x[-1]
final_y = path_y[-1]

print("\n========== FINAL ROBOT POSITION ==========")
print(f"Final Robot Position: X = {final_x}, Y = {final_y}")
print("==========================================")

# --------------------------------
# 9. FINAL CLEANING REPORT
# --------------------------------

print("\n========== FINAL CLEANING REPORT ==========")
print("Total Glass Grid Points:", total_points)
print("Safe Points Covered:", cleaned_points)
print("Cleaning Coverage:", round(cleaning_percentage, 2), "%")
print("Potential Dirty Locations:", len(dirty_grid_points))
print("Total Planned Positions:", len(path_x))
print("Final Robot Position: X =", path_x[-1], "Y =", path_y[-1])
print("Robot Simulation Completed!")
print("===========================================", flush=True)
# --------------------------------
# DIRTY-LOCATION CLEANING SUMMARY
# --------------------------------

# Calculate dirty locations covered by the robot path

cleaned_dirty_locations = (
    set(dirty_grid_points) & set(zip(path_x, path_y))
)

total_dirty_locations = len(dirty_grid_points)

visited_dirty_locations = len(cleaned_dirty_locations)

unvisited_dirty_locations = (
    total_dirty_locations - visited_dirty_locations
)

if total_dirty_locations > 0:
    dirty_cleaning_percentage = (
        visited_dirty_locations / total_dirty_locations
    ) * 100
else:
    dirty_cleaning_percentage = 0

print("\n========== DIRTY-LOCATION CLEANING SUMMARY ==========")
print("Total Dirty Locations:", total_dirty_locations)
print("Visited Dirty Locations:", visited_dirty_locations)
print("Unvisited Dirty Locations:", unvisited_dirty_locations)
print("Dirty-Location Coverage:", round(dirty_cleaning_percentage, 2), "%")
print("=====================================================")

# --------------------------------
# UNVISITED DIRTY LOCATIONS
# --------------------------------

unvisited_dirty_locations = (
    set(dirty_grid_points) - cleaned_dirty_locations
)

print("\nUnvisited Dirty Locations:")
print(unvisited_dirty_locations)

print(
    "Total Unvisited Dirty Locations:",
    len(unvisited_dirty_locations)
)
# FINAL EXECUTION VERIFICATION

print("\n========== FINAL EXECUTION VERIFICATION ==========")

all_safe_points_visited = set(safe_targets).issubset(
    set(zip(path_x, path_y))
)

all_dirty_points_visited = set(dirty_grid_points).issubset(
    set(zip(path_x, path_y))
)

continuous_movement = all(
    abs(path_x[i] - path_x[i-1]) +
    abs(path_y[i] - path_y[i-1]) == 1
    for i in range(1, len(path_x))
)

print("All Safe Points Visited:", all_safe_points_visited)
print("All Dirty Points Visited:", all_dirty_points_visited)
print("Continuous Robot Movement:", continuous_movement)
print("Obstacle Avoidance:", not obstacle_collision)
print("Grid Boundary Check:", inside_grid)

print("===================================================")
print("\nDisplaying CNN Confusion Matrix...")
show_confusion_matrix()