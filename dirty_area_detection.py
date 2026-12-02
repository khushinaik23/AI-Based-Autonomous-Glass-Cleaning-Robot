import cv2
import numpy as np

print("Dirty area detection starting...")

# 1. Load glass image
image_path = "images/glass.jpeg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

# 2. Resize image
image = cv2.resize(image, (500, 500))

# 3. Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 4. Apply Gaussian blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 5. Detect dark areas using thresholding
_, thresh = cv2.threshold(
    blur, 100, 255, cv2.THRESH_BINARY_INV
)

# 6. Divide glass into grid
rows = 4
cols = 4

height, width = gray.shape

cell_h = height // rows
cell_w = width // cols

dirty_locations = []
visited_locations = []

# 7. Analyze each grid cell
for row in range(rows):
    for col in range(cols):

        y1 = row * cell_h
        y2 = (row + 1) * cell_h

        x1 = col * cell_w
        x2 = (col + 1) * cell_w

        cell = thresh[y1:y2, x1:x2]

        dirty_pixels = np.count_nonzero(cell)
        total_pixels = cell.size

        dirty_ratio = dirty_pixels / total_pixels

        # Threshold to identify dirty regions
        if dirty_ratio > 0.12:

            dirty_locations.append((row, col))

            # Draw red rectangle
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                image,
                "DIRTY",
                (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

        else:

            visited_locations.append((row, col))

            # Draw green rectangle
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

# 8. Calculate dirty percentage
total_locations = rows * cols

dirty_percentage = (
    len(dirty_locations) / total_locations
) * 100

clean_percentage = 100 - dirty_percentage

# 9. Display results
print("\n----- DIRTY AREA RESULTS -----")

print("Total locations:", total_locations)
print("Dirty locations:", len(dirty_locations))
print("Clean locations:", len(visited_locations))

print("Dirty percentage:", round(dirty_percentage, 2), "%")
print("Clean percentage:", round(clean_percentage, 2), "%")

print("Dirty location coordinates:", dirty_locations)

# 10. Save output image
cv2.imwrite("detected_dirty_areas.png", image)

# 11. Show image
cv2.imshow("Glass Dirty Area Detection", image)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nDetection completed!")
import json

with open("dirty_locations.json", "w") as file:
    json.dump(dirty_locations, file)

print("Dirty locations saved to dirty_locations.json")