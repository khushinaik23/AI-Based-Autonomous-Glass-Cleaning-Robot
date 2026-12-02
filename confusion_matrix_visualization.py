import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def show_confusion_matrix():

    print("\nLoading CNN model for confusion matrix...")

    model = tf.keras.models.load_model("glass_clean_dirty_cnn.keras")

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        "dataset/test",
        image_size=(128, 128),
        batch_size=32,
        label_mode="binary",
        shuffle=False
    )

    class_names = test_dataset.class_names

    y_true = np.concatenate([
        labels.numpy().flatten()
        for images, labels in test_dataset
    ])

    predictions = model.predict(test_dataset, verbose=0)
    y_pred = (predictions.flatten() >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(cmap="Blues", values_format="d")

    plt.title("CNN Confusion Matrix")
    plt.tight_layout()

    plt.savefig("Project_Results/confusion_matrix.png", dpi=300)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion matrix saved successfully!")

    plt.show()