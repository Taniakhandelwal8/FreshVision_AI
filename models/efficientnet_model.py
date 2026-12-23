
"""
FreshVision AI
Task 1.3: EfficientNet-B0 Model Architecture

Subtask 1.3.1: Transfer-Learning Backbone
Subtask 1.3.2: Classification Head
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0

# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

IMG_SIZE = 224
NUM_CLASSES = 20
DROPOUT_RATE = 0.3

print("Building FreshVision AI model...")


# ==========================================
# 2. EFFICIENTNET-B0 BACKBONE
# ==========================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained backbone
base_model.trainable = False

print("EfficientNet-B0 backbone loaded.")
print("Pretrained layers frozen:", not base_model.trainable)


# ==========================================
# 3. MODEL INPUT
# ==========================================

inputs = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name="input_image"
)


# ==========================================
# 4. FEATURE EXTRACTION
# ==========================================

x = base_model(inputs, training=False)


# ==========================================
# 5. CLASSIFICATION HEAD
# ==========================================

# Global Average Pooling
x = layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)

# Dropout
x = layers.Dropout(
    DROPOUT_RATE,
    name="dropout"
)(x)

# 20-class output
outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="classification_output"
)(x)


# ==========================================
# 6. COMPLETE MODEL
# ==========================================

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="FreshVision_EfficientNetB0"
)


# ==========================================
# 7. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 8. VERIFY MODEL ARCHITECTURE
# ==========================================

assert model.input_shape == (None, 224, 224, 3)
assert model.output_shape == (None, 20)
assert base_model.trainable is False

print("\nMODEL SUMMARY")
model.summary()


# ==========================================
# 9. SAVE MODEL ARCHITECTURE
# ==========================================

model_json = model.to_json()

with open(
    "models/efficientnet_architecture.json",
    "w"
) as file:
    file.write(model_json)


# Save model with pretrained backbone
model.save("models/freshvision_efficientnet.keras")


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n================================")
print("FRESHVISION AI MODEL CREATED")
print("================================")
print("Architecture: EfficientNet-B0")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Number of classes:", NUM_CLASSES)
print("Dropout:", DROPOUT_RATE)
print("Backbone frozen:", not base_model.trainable)
print("Model files saved successfully.")
