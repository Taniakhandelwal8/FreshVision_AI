import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from data_pipeline import create_datasets

# Project paths
MODEL_PATH = Path("models/freshvision_efficientnet_finetuned.keras")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== TASK 2.3.1: MODEL EVALUATION ==========")

# Load test dataset
print("\nLoading test dataset...")
_, _, test_ds, class_names = create_datasets()

print("Number of classes:", len(class_names))
print("Number of test images:", 160)

# Load fine-tuned model
print("\nLoading fine-tuned EfficientNet-B0 model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# Compile model for evaluation
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully!")

# Evaluate model
print("\nEvaluating model on test dataset...")
test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

# Generate predictions
print("\nGenerating predictions...")
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

# Display results
print("\n========== EVALUATION RESULTS ==========")
print(f"Test Loss       : {test_loss:.4f}")
print(f"Test Accuracy   : {accuracy * 100:.2f}%")
print(f"Precision       : {precision * 100:.2f}%")
print(f"Recall          : {recall * 100:.2f}%")
print(f"F1-Score        : {f1 * 100:.2f}%")

# Save evaluation metrics
metrics = {
    "test_loss": float(test_loss),
    "test_accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_score_macro": float(f1),
    "total_test_images": int(len(y_true)),
    "number_of_classes": int(len(class_names)),
    "class_names": class_names
}

output_path = REPORT_DIR / "evaluation_metrics.json"

with open(output_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nMetrics saved to:", output_path)
print("\nTASK 2.3.1 COMPLETED SUCCESSFULLY!")

