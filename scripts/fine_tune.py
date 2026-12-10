import tensorflow as tf
import json
import csv
from pathlib import Path
from data_pipeline import create_datasets

INPUT_MODEL = "models/freshvision_efficientnet_head_trained.keras"
BEST_MODEL = "models/freshvision_finetuned_best.keras"
FINAL_MODEL = "models/freshvision_efficientnet_finetuned.keras"
HISTORY_FILE = "reports/fine_tuning_history.csv"

EPOCHS = 10
LEARNING_RATE = 0.00001
UNFREEZE_LAST_LAYERS = 30

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

print("\nLoading datasets...")
train_ds, val_ds, test_ds, class_names = create_datasets()

print("\nLoading head-trained model...")
model = tf.keras.models.load_model(
    INPUT_MODEL,
    compile=False
)

base_model = model.get_layer("efficientnetb0")

# Unfreeze the EfficientNet base, then selectively freeze layers.
base_model.trainable = True

for layer in base_model.layers:
    layer.trainable = False

# Unfreeze only the last selected layers.
for layer in base_model.layers[-UNFREEZE_LAST_LAYERS:]:
    if not isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = True

# Keep every Batch Normalization layer frozen.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

trainable_count = sum(
    tf.size(v).numpy() for v in model.trainable_weights
)

print("\n========== FINE-TUNING ==========")
print("EfficientNet-B0 trainable:", base_model.trainable)
print("Last layers selected:", UNFREEZE_LAST_LAYERS)
print("Batch Normalization layers: Frozen")
print("Learning rate:", LEARNING_RATE)
print("Epochs:", EPOCHS)
print("Trainable parameters:", trainable_count)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        BEST_MODEL,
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
        min_lr=0.0000001,
        verbose=1
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Load the best validation checkpoint.
best_model = tf.keras.models.load_model(
    BEST_MODEL,
    compile=False
)

best_model.save(FINAL_MODEL)

with open("models/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

with open(HISTORY_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch", "accuracy", "val_accuracy", "loss", "val_loss"
    ])

    for i in range(len(history.history["loss"])):
        writer.writerow([
            i + 1,
            history.history["accuracy"][i],
            history.history["val_accuracy"][i],
            history.history["loss"][i],
            history.history["val_loss"][i]
        ])

print("\n========== FINE-TUNING COMPLETED ==========")
print("Best validation accuracy:",
      max(history.history["val_accuracy"]))
print("Fine-tuned model:", FINAL_MODEL)
print("Training history:", HISTORY_FILE)

# Evaluate the saved best model on the held-out test dataset.
print("\n========== TEST EVALUATION ==========")
best_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

test_loss, test_accuracy = best_model.evaluate(test_ds)

print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)
print("\nTASK 2.2.2 FINISHED!")
