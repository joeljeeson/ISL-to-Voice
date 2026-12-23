
import matplotlib.pyplot as plt
from PIL import Image
import os
import random

letters = ["W", "S", "Z"]

for letter in letters:

    train_folder = os.path.join("Dataset", "Training", letter)
    test_folder = os.path.join("Dataset", "Testing", letter)

    train_images = os.listdir(train_folder)
    test_images = os.listdir(test_folder)

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))

    fig.suptitle(f"Letter {letter}: Training vs Testing")

    for i in range(5):

        train_img = Image.open(
            os.path.join(train_folder, random.choice(train_images))
        )

        test_img = Image.open(
            os.path.join(test_folder, random.choice(test_images))
        )

        axes[0, i].imshow(train_img)
        axes[0, i].axis("off")

        axes[1, i].imshow(test_img)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Training", fontsize=12)
    axes[1, 0].set_ylabel("Testing", fontsize=12)

    plt.tight_layout()
    plt.show()
