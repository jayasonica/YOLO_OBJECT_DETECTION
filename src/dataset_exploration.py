
from pathlib import Path
from collections import Counter
import yaml
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "PPE"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

with open(DATASET / "data.yaml", "r") as file:
    config = yaml.safe_load(file)

CLASSES = config["names"]

splits = ["train", "valid", "test"]
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
total_objects = Counter()
class_images = Counter()
missing_labels = []
invalid_boxes = []
empty_labels = []

print("\n========== DATASET EXPLORATION ==========")

for split in splits:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions
    ]

    labels = list(label_dir.glob("*.txt"))

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Annotation files:", len(labels))

    total_images += len(images)

    label_stems = {p.stem for p in labels}

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_labels.append(str(image_path))
            continue

        with open(label_path, "r") as file:
            lines = [line.strip() for line in file if line.strip()]

        if not lines:
            empty_labels.append(str(label_path))
            continue

        for line in lines:
            values = line.split()

            if len(values) != 5:
                invalid_boxes.append(str(label_path))
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                invalid_boxes.append(str(label_path))
                continue

            if (
                class_id < 0 or class_id >= len(CLASSES)
                or not all(0 <= v <= 1 for v in [x, y, w, h])
                or w <= 0 or h <= 0
                or x - w / 2 < 0
                or y - h / 2 < 0
                or x + w / 2 > 1
                or y + h / 2 > 1
            ):
                invalid_boxes.append(str(label_path))
                continue

            total_objects[class_id] += 1
            class_images[class_id] += 1

print("\n========== FINAL SUMMARY ==========")
print("Total images:", total_images)

print("\nOBJECT DISTRIBUTION")

for class_id, name in enumerate(CLASSES):
    print(f"{name}: {total_objects[class_id]}")

print("\nMissing annotation files:", len(missing_labels))
print("Empty annotation files:", len(empty_labels))
print("Invalid bounding boxes:", len(invalid_boxes))

print("\n========== CLASS DISTRIBUTION GRAPH ==========")

names = [name for name in CLASSES]
counts = [total_objects[i] for i in range(len(CLASSES))]

plt.figure(figsize=(9, 5))
plt.bar(names, counts)
plt.title("PPE Dataset - Object Class Distribution")
plt.xlabel("Object Classes")
plt.ylabel("Number of Annotations")
plt.tight_layout()

graph_path = RESULTS / "class_distribution.png"
plt.savefig(graph_path)
plt.show()

print("\nGraph saved:", graph_path)

print("\nDataset exploration completed.")
