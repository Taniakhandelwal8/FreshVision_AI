import tensorflow as tf
import json
import csv
from pathlib import Path
from data_pipeline import create_datasets

MODEL_PATH = "models/freshvision_efficientnet.keras"
BEST_MODEL_PATH = "models/freshvision_head_best.keras"
FINAL_MODEL_PATH = "models/freshvision_efficientnet_head_trained.keras"
HISTORY_PATH = "reports/head_training_history.csv"

EPOCHS = 10
LEARNING_RATE = 0.001

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

print("\nLoading datasets...")
train_ds, val_ds, test_ds, class_names = create_datasets()

print("\nLoading original EfficientNet-B0 model...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Freeze EfficientNet-B0 base
base_model = model.get_layer("efficientnetb0")
base_model.trainable = False

# Compile with a fresh optimizer
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== INITIAL TRAINING ==========")
print("Training stage: Classification head only")
print("EfficientNet-B0 frozen:", not base_model.trainable)
print("Learning rate:", LEARNING_RATE)
print("Epochs:", EPOCHS)

print("Trainable parameters:",
      sum(tf.size(v).numpy() for v in model.trainable_weights))

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        BEST_MODEL_PATH,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.000001,
        verbose=1
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Load and save the best checkpoint
best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH,
    compile=False
)

best_model.save(FINAL_MODEL_PATH)

# Save class names
with open("models/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

# Save training history
with open(HISTORY_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "accuracy", "val_accuracy", "loss", "val_loss"])

    for i in range(len(history.history["loss"])):
        writer.writerow([
            i + 1,
            history.history["accuracy"][i],
            history.history["val_accuracy"][i],
            history.history["loss"][i],
            history.history["val_loss"][i]
        ])

print("\n========== TRAINING COMPLETED ==========")
print("Best validation accuracy:",
      max(history.history["val_accuracy"]))
print("Trained model:", FINAL_MODEL_PATH)
print("Training history:", HISTORY_PATH)
print("Class names: models/class_names.json")
