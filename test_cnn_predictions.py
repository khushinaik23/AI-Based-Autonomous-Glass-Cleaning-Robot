import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

print("Loading CNN Model...")

model = tf.keras.models.load_model("glass_clean_dirty_cnn.keras")

dataset_path = "dataset/test"
classes = ["clean", "dirty"]

images_list = []

for category in classes:
    folder = os.path.join(dataset_path, category)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for file in files[:3]:
        images_list.append((os.path.join(folder, file), category))

print("Images selected:", len(images_list))

# Create results folder automatically
os.makedirs("Project_Results", exist_ok=True)

plt.figure(figsize=(12, 8))

for i, (image_path, actual) in enumerate(images_list):

    image = cv2.imread(image_path)

    if image is None:
        print("Image not loaded:", image_path)
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(image, (128, 128))
    input_image = np.expand_dims(resized, axis=0)

    prediction = model.predict(input_image, verbose=0)[0][0]

    predicted = "dirty" if prediction >= 0.5 else "clean"

    confidence = prediction * 100 if predicted == "dirty" else (1 - prediction) * 100

    print("---------------------------")
    print("Actual:", actual)
    print("Predicted:", predicted)
    print("Confidence:", round(confidence, 2), "%")

    plt.subplot(2, 3, i + 1)
    plt.imshow(image)
    plt.title(f"Actual: {actual}\nPredicted: {predicted}")
    plt.axis("off")

plt.tight_layout()

# Save graph
output_path = os.path.abspath("Project_Results/sample_predictions.png")

plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("\nGraph saved at:")
print(output_path)

# Display graph
plt.show()

print("\nSample prediction testing completed!")