import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os

print("Loading Final Project Results...")

# 1. Load original glass image
image = cv2.imread("images/glass.jpeg")

if image is None:
    raise FileNotFoundError("Glass image not found!")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. Load CNN model
model = tf.keras.models.load_model("glass_clean_dirty_cnn.keras")

resized = cv2.resize(image_rgb, (128, 128))
input_image = np.expand_dims(resized, axis=0)

prediction = model.predict(input_image, verbose=0)[0][0]

if prediction >= 0.5:
    result = "DIRTY"
else:
    result = "CLEAN"

# 3. Detect dirty regions
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

_, threshold = cv2.threshold(
    blur, 100, 255, cv2.THRESH_BINARY_INV
)

contours, _ = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

detected = image_rgb.copy()
mask = np.zeros(gray.shape, dtype=np.uint8)

count = 0

for contour in contours:
    area = cv2.contourArea(contour)

    if 100 < area < 5000:
        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            detected,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        cv2.drawContours(mask, [contour], -1, 255, -1)
        count += 1

# 4. Simulate cleaning using inpainting
cleaned = cv2.inpaint(
    image,
    mask,
    5,
    cv2.INPAINT_TELEA
)

cleaned_rgb = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)

# 5. Display final dashboard
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Glass")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(detected)
plt.title("Detected Dirty Regions")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cleaned_rgb)
plt.title("Simulated Cleaned Glass")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.text(
    0.1, 0.8,
    f"CNN Classification: {result}\n\n"
    f"Dirty Probability: {prediction*100:.2f}%\n\n"
    f"Detected Regions: {count}\n\n"
    f"Previous CNN Test Accuracy: 88.89%",
    fontsize=13
)
plt.title("Project Results")
plt.axis("off")

plt.tight_layout()

plt.savefig("final_project_dashboard.png")
plt.show()

print("\n========== FINAL PROJECT RESULTS ==========")
print("CNN Classification:", result)
print("Dirty Probability:", round(prediction*100, 2), "%")
print("Detected Dirty Regions:", count)
print("Dashboard saved successfully!")
print("===========================================")