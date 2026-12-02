import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

print("Loading CNN model...")

model = tf.keras.models.load_model("glass_clean_dirty_cnn.keras")

print("Model loaded successfully!")

# Image to test
image_path = "images/glass.jpeg"

# Load image
img = load_img(image_path, target_size=(128, 128))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
prediction = model.predict(img_array)

print("\nPrediction score:", prediction[0][0])

if prediction[0][0] < 0.5:
    print("Result: CLEAN GLASS")
else:
    print("Result: DIRTY GLASS")