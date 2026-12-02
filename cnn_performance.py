import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# --------------------------------
# 1. LOAD CNN MODEL
# --------------------------------

print("Loading CNN Model...")

model = tf.keras.models.load_model(
    "glass_clean_dirty_cnn.keras"
)

print("CNN Model Loaded Successfully!")

# --------------------------------
# 2. LOAD TEST DATASET
# --------------------------------

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(128, 128),
    batch_size=32,
    label_mode="binary",
    shuffle=False
)

class_names = test_dataset.class_names

print("\nClasses:", class_names)

# --------------------------------
# 3. GET ACTUAL LABELS
# --------------------------------

y_true = np.concatenate([
    labels.numpy().flatten()
    for images, labels in test_dataset
])

# --------------------------------
# 4. PREDICT USING CNN
# --------------------------------

predictions = model.predict(
    test_dataset,
    verbose=0
)

y_pred = (predictions.flatten() >= 0.5).astype(int)

# --------------------------------
# 5. CONFUSION MATRIX
# --------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# --------------------------------
# 6. CLASSIFICATION REPORT
# --------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        zero_division=0
    )
)

# --------------------------------
# 7. FINAL ACCURACY
# --------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n========== CNN PERFORMANCE ==========")

print(
    "CNN Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("Total Test Images:", len(y_true))

print("====================================")