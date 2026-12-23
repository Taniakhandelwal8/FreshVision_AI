import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from data_pipeline import create_datasets

# Paths
MODEL_PATH = Path("models/freshvision_efficientnet_finetuned.keras")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== TASK 2.3.2: CLASSIFICATION REPORT AND CONFUSION MATRIX ==========")

# Load test dataset and class names
print("\nLoading test dataset...")
_, _, test_ds, class_names = create_datasets()

# Load trained model
print("\nLoading fine-tuned model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model loaded and compiled successfully!")

# Actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

# Predicted labels
print("\nGenerating predictions...")
predictions = model.predict(test_ds, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
    digits=4
)

print(report)

# Save text report
with open(REPORT_DIR / "classification_report.txt", "w", encoding="utf-8") as file:
    file.write(report)

# Save CSV report
report_dict = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

import pandas as pd

report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(REPORT_DIR / "classification_report.csv")

print("Classification report saved.")

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

# Save confusion matrix CSV
cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

# Plot confusion matrix
plt.figure(figsize=(18, 15))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("FreshVision AI - Confusion Matrix")
plt.colorbar()

positions = np.arange(len(class_names))

plt.xticks(positions, class_names, rotation=90, fontsize=8)
plt.yticks(positions, class_names, fontsize=8)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

threshold = cm.max() / 2 if cm.size else 0

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black",
            fontsize=7
        )

plt.tight_layout()

image_path = REPORT_DIR / "confusion_matrix.png"
plt.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nConfusion matrix saved.")
print("Files saved in:", REPORT_DIR)

print("\nGenerated files:")
print("- classification_report.txt")
print("- classification_report.csv")
print("- confusion_matrix.csv")
print("- confusion_matrix.png")

print("\nTASK 2.3.2 COMPLETED SUCCESSFULLY!")
