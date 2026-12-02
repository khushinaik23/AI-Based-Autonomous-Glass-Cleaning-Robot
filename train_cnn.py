print("CNN is starting!")
import tensorflow as tf
from tensorflow.keras import layers, models

# --------------------------------
# 1. DATASET PATH
# --------------------------------

dataset_path = "dataset"

img_size = (128, 128)
batch_size = 32

# --------------------------------
# 2. LOAD TRAINING DATA
# --------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary"
)

# --------------------------------
# 3. LOAD VALIDATION DATA
# --------------------------------

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/valid",
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary"
)

# --------------------------------
# 4. LOAD TEST DATA
# --------------------------------

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary"
)

# --------------------------------
# 5. CNN MODEL
# --------------------------------

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Rescaling(1./255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])

# --------------------------------
# 6. COMPILE MODEL
# --------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# --------------------------------
# 7. DISPLAY MODEL
# --------------------------------

model.summary()

# --------------------------------
# 8. TRAIN CNN
# --------------------------------

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# --------------------------------
# 9. TEST MODEL
# --------------------------------

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nCNN TEST RESULTS")
print("Test Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# --------------------------------
# 10. SAVE MODEL
# --------------------------------

model.save("glass_clean_dirty_cnn.keras")

print("\nCNN model saved successfully!")