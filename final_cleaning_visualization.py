import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# 1. LOAD ORIGINAL GLASS IMAGE
# --------------------------------

image_path = "images/glass.jpeg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Glass image not found!")
    exit()

original = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

# --------------------------------
# 2. DETECT DIRTY AREAS
# --------------------------------

gray = cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)

blurred = cv2.GaussianBlur(
    gray, (5, 5), 0
)

_, threshold = cv2.threshold(
    blurred,
    100,
    255,
    cv2.THRESH_BINARY_INV
)

contours, _ = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# --------------------------------
# 3. CREATE DIRTY REGION MASK
# --------------------------------

mask = np.zeros(
    gray.shape,
    dtype=np.uint8
)

detected = original.copy()

dirty_count = 0

for contour in contours:

    area = cv2.contourArea(contour)

    if 100 < area < 5000:

        dirty_count += 1

        cv2.drawContours(
            mask,
            [contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            detected,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

# --------------------------------
# 4. SIMULATE GLASS CLEANING
# --------------------------------

cleaned = cv2.inpaint(
    image,
    mask,
    5,
    cv2.INPAINT_TELEA
)

cleaned = cv2.cvtColor(
    cleaned,
    cv2.COLOR_BGR2RGB
)

# --------------------------------
# 5. DISPLAY FINAL RESULTS
# --------------------------------

plt.figure(figsize=(16, 6))

plt.subplot(1, 3, 1)

plt.imshow(original)

plt.title("Original Glass")

plt.axis("off")


plt.subplot(1, 3, 2)

plt.imshow(detected)

plt.title("Detected Dirty Areas")

plt.axis("off")


plt.subplot(1, 3, 3)

plt.imshow(cleaned)

plt.title("Simulated Cleaned Glass")

plt.axis("off")

plt.suptitle(
    "AI-Based Autonomous Glass Cleaning Robot",
    fontsize=15
)

plt.tight_layout()

# --------------------------------
# 6. SAVE FINAL RESULTS
# --------------------------------

plt.savefig(
    "final_cleaning_results.png",
    dpi=300,
    bbox_inches="tight"
)

cv2.imwrite(
    "simulated_cleaned_glass.png",
    cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR)
)

print("\nFINAL CLEANING VISUALIZATION")
print("--------------------------------")
print("Dirty regions detected:", dirty_count)
print("Simulated cleaning completed!")
print("Final images saved successfully!")
print("--------------------------------")

plt.show()