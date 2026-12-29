
from pathlib import Path
import random
import cv2
import yaml
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "PPE"
OUTPUT = ROOT / "outputs" / "annotations"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(DATASET / "data.yaml", "r") as file:
    config = yaml.safe_load(file)

CLASSES = config["names"]

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

images = list(IMAGE_DIR.glob("*"))

images = [
    image for image in images
    if image.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

random.seed(42)
samples = random.sample(images, min(6, len(images)))

for index, image_path in enumerate(samples):

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    image = cv2.imread(str(image_path))

    if image is None or not label_path.exists():
        continue

    height, width = image.shape[:2]

    with open(label_path, "r") as file:
        annotations = file.readlines()

    for annotation in annotations:

        values = annotation.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        x_center, y_center, box_width, box_height = map(
            float, values[1:]
        )

        x_center *= width
        y_center *= height
        box_width *= width
        box_height *= height

        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        color = (0, 255, 0)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        class_name = CLASSES[class_id]

        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    output_path = OUTPUT / f"annotation_{index + 1}.jpg"

    cv2.imwrite(str(output_path), image)

    print("Saved:", output_path)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(image_rgb)
    plt.title(f"Ground Truth Annotation {index + 1}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

print("\nAnnotation visualization completed.")
