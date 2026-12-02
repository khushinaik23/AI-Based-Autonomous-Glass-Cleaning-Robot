import tensorflow as tf
import numpy as np

# Load trained CNN model
print("Loading CNN Model...")

model = tf.keras.models.load_model(
    "glass_clean_dirty_cnn.keras"
)

print("CNN Model Loaded Successfully!")

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(128, 128),
    batch_size=32,
    label_mode="binary",
    shuffle=False
)

# Display class names
print("\nClass Names:", test_dataset.class_names)

# Evaluate CNN
test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

# Display results
print("\n========== FINAL CNN EVALUATION ==========")

print("Test Loss:", round(test_loss, 4))

print(
    "CNN Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)

print("==========================================")

# Generate predictions
predictions = model.predict(
    test_dataset,
    verbose=0
)

print("\nCNN Evaluation Completed Successfully!")