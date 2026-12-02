import cv2
import numpy as np


# Load the glass image
image = cv2.imread("images/glass.jpeg")

if image is None:
    print("Image not found!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect dark regions
_, dirty_mask = cv2.threshold(
    blurred,
    100,
    255,
    cv2.THRESH_BINARY_INV
)

# Find contours
contours, _ = cv2.findContours(
    dirty_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Create copy for marking
result = image.copy()

for contour in contours:

    area = cv2.contourArea(contour)

    if area > 100:

        x, y, w, h = cv2.boundingRect(contour)

        # Draw red rectangle
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

# Add labels
cv2.putText(
    image,
    "Original Glass",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.putText(
    result,
    "Detected Dirty Regions",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    2
)

# Resize both images to the same size
image = cv2.resize(image, (600, 400))
result = cv2.resize(result, (600, 400))

# Put images side by side
combined = np.hstack((image, result))

# Display
cv2.imshow("Glass Cleaning Computer Vision", combined)

cv2.waitKey(0)
cv2.destroyAllWindows()