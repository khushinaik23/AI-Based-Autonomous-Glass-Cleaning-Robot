import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
print("Loading CNN Model...")
model = tf.keras.models.load_model("glass_clean_dirty_cnn.keras")
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/valid",
    image_size=(128, 128),
    batch_size=32,
    label_mode="binary",
    shuffle=False
)
y_true = np.concatenate([
    labels.numpy().ravel()
    for images, labels in validation_dataset
]).astype(int)
predictions = model.predict(validation_dataset).ravel()
for threshold in [0.50, 0.35]:
    y_pred = (predictions >= threshold).astype(int)
    print("\nThreshold:", threshold)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["clean", "dirty"],
        zero_division=0
    ))