import os
from PIL import Image


for item in os.listdir(os.path.dirname(os.path.abspath(__file__))):
    print(item)

TEST_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Dataset",
    "Testing"
)

print("Checking folder:", os.path.abspath(TEST_DIR))
print("Folder exists:", os.path.exists(TEST_DIR))

bad_files = []
valid_files = 0
total_files = 0

for root, dirs, files in os.walk(TEST_DIR):
    for file in files:
        path = os.path.join(root, file)

        total_files += 1

        try:
            with Image.open(path) as img:
                img.verify()
            valid_files += 1

        except Exception as e:
            bad_files.append((path, str(e)))

print("\nTotal files:", total_files)
print("Valid images:", valid_files)
print("Bad files:", len(bad_files))

for path, error in bad_files:
    print("\nProblem:", path)
    print("Reason:", error)