
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# 1. Load the saved model
model = tf.keras.models.load_model("isl_model.keras")

# 2. Load the testing dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset/Testing",
    image_size=(128, 128),
    batch_size=32,
    shuffle=False,
    label_mode="int"
)

# 3. Get the actual class names
class_names = test_ds.class_names

print("Classes:", class_names)

# 4. Get actual labels and model predictions
actual_labels = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds)

predicted_labels = np.argmax(predictions, axis=1)

# 5. Generate confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels
)

# 6. Display confusion matrix
plt.figure(figsize=(16, 13))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Letter")
plt.ylabel("Actual Letter")
plt.title("ISL Model - Confusion Matrix")

plt.tight_layout()

# 7. Save the image
plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

# 8. Print individual class performance
print("\nClassification Report:\n")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names
    )
)
print("\nW predictions:")

w_index = class_names.index("W")

w_mask = actual_labels == w_index

w_predictions = predicted_labels[w_mask]

unique, counts = np.unique(
    w_predictions,
    return_counts=True
)

for letter_index, count in zip(unique, counts):
    print(class_names[letter_index], ":", count)




print("\nWhere are actual W images being classified?")

w_index = class_names.index("W")

w_mask = actual_labels == w_index

w_predictions = predicted_labels[w_mask]

unique, counts = np.unique(
    w_predictions,
    return_counts=True
)

for index, count in zip(unique, counts):
    print(f"{class_names[index]}: {count}")
