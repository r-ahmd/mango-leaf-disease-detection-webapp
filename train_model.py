"""
Train Mango Disease Detection Model
Run this script to train the model on your local machine.
"""
import tensorflow as tf
import numpy as np
import os

print("=== Mango Disease Detection Model Training ===")
print("")

# Settings
IMG_SIZE = 300
BATCH_SIZE = 16
EPOCHS = 10
DATASET_PATH = "/media/mr/Free Space/IP project/Mango Leaf Disease Dataset"

print(f"Dataset path: {DATASET_PATH}")
print(f"Classes found: {os.listdir(DATASET_PATH)}")
print("")

# Load dataset
print("Loading dataset...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print(f"Classes: {class_names}")
print(f"Training batches: {len(train_dataset)}")
print(f"Validation batches: {len(val_dataset)}")
print("")

# Optimize datasets
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.prefetch(AUTOTUNE)

# Build model with transfer learning
print("Building model (EfficientNetB0)...")
base_model = tf.keras.applications.EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

# Build full model
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.applications.efficientnet.preprocess_input(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
print("")

# Train
print(f"Training for {EPOCHS} epochs...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# Save model
model.save("model/mango_model.keras")
print("")
print("Model saved to: model/mango_model.keras")
print("")
print("Training complete! Now run: ./run.sh")
