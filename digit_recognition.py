import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score,
                             recall_score, f1_score)

# Same results on every run
keras.utils.set_random_seed(42)

# Save everything next to this script, so dashboard.py can find it
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def out(name):
    return os.path.join(BASE_DIR, name)


# 1. Load and prepare data
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)   # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, -1)

# 2. Model (same architecture as before)
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# 3. Train
history = model.fit(x_train, y_train, epochs=10, batch_size=128,
                    validation_split=0.1, verbose=1)

# 4. Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
y_pred = np.argmax(model.predict(x_test), axis=1)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. Metrics for the dashboard (model_metrics.json)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro")
recall = recall_score(y_test, y_pred, average="macro")
f1 = f1_score(y_test, y_pred, average="macro")

model_metrics = {
    "accuracy": round(float(accuracy * 100), 2),
    "loss": round(float(test_loss), 4),
    "precision": round(float(precision * 100), 2),
    "recall": round(float(recall * 100), 2),
    "f1_score": round(float(f1 * 100), 2),
    "model_name": "DigitAI Advanced CNN",
    "dataset": "MNIST"
}

with open(out("model_metrics.json"), "w") as f:
    json.dump(model_metrics, f, indent=4)
print("Saved model_metrics.json:", model_metrics)

# 6. Plots: accuracy curve, loss curve, confusion matrix
plt.figure(figsize=(6, 4))
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.title("Training Accuracy")
plt.tight_layout()
plt.savefig(out("accuracy_curve.png"))
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Training Loss")
plt.tight_layout()
plt.savefig(out("loss_curve.png"))
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(out("confusion_matrix.png"))
plt.close()

# 7. Sample predictions (first 10 test images)
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(f"Pred: {y_pred[i]}")
    plt.axis("off")
plt.tight_layout()
plt.savefig(out("sample_predictions.png"))
plt.close()

# 8. Wrong predictions (where the model failed)
wrong = np.where(y_pred != y_test)[0][:10]
if len(wrong) > 0:
    plt.figure(figsize=(10, 4))
    for i, idx in enumerate(wrong):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[idx].squeeze(), cmap="gray")
        plt.title(f"True: {y_test[idx]}, Pred: {y_pred[idx]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out("wrong_predictions.png"))
    plt.close()

# 9. Save model
model.save(out("mnist_cnn_model.keras"))
print("Model saved as mnist_cnn_model.keras")
print("All files saved in:", BASE_DIR)
