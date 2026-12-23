import tensorflow as tf
from pathlib import Path

# Configuration
DATA_DIR = Path("data/processed/splits")
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE

# Data augmentation layers
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomContrast(0.10),
], name="data_augmentation")


def load_split(split_name, shuffle=False):
    folder = DATA_DIR / split_name

    dataset = tf.keras.utils.image_dataset_from_directory(
        folder,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=shuffle,
        seed=SEED
    )

    return dataset


def create_datasets():

    print("\nLoading training dataset...")
    train_ds = load_split("train", shuffle=True)

    class_names = train_ds.class_names

    print("\nLoading validation dataset...")
    val_ds = load_split("validation", shuffle=False)

    print("\nLoading test dataset...")
    test_ds = load_split("test", shuffle=False)

    # Verify identical class ordering
    assert class_names == val_ds.class_names
    assert class_names == test_ds.class_names
    assert len(class_names) == 20

    # Apply augmentation only to training images
    train_ds = train_ds.map(
        lambda images, labels: (
            augmentation(images, training=True),
            labels
        ),
        num_parallel_calls=AUTOTUNE
    )

    # Prefetch for efficient loading
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":

    train_ds, val_ds, test_ds, class_names = create_datasets()

    print("\n========== PIPELINE VERIFICATION ==========")

    print("Number of classes:", len(class_names))
    print("Class names:", class_names)

    images, labels = next(iter(train_ds))

    print("\nTraining batch shape:", images.shape)
    print("Training labels shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Pixel range:", float(tf.reduce_min(images)),
          "to", float(tf.reduce_max(images)))

    print("\nTraining batches:", train_ds.cardinality().numpy())
    print("Validation batches:", val_ds.cardinality().numpy())
    print("Test batches:", test_ds.cardinality().numpy())

    print("\nDATA PIPELINE CREATED SUCCESSFULLY!")
