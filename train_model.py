
import tensorflow as tf

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# Load training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset/Training",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Load validation dataset
validation_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset/Validation",
    image_size=IMG_SIZE, 
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Load testing dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset/Testing",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Get class names
class_names = train_ds.class_names

print("Classes:", class_names)
print("Number of classes:", len(class_names))

# Build CNN model
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(26, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model structure
model.summary()

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train model
history = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping]
)

# Evaluate model on testing dataset
test_loss, test_accuracy = model.evaluate(test_ds)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Save trained model
model.save("isl_model.keras")

print("Model saved successfully!")
