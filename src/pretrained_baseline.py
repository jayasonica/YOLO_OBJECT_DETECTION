
from pathlib import Path
import time
import cv2
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "PPE" / "test" / "images"
OUTPUT = ROOT / "outputs" / "pretrained_baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Ultralytics Version:", ultralytics.__version__)
print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    DEVICE = 0
else:
    DEVICE = "cpu"

print("\nLoading pretrained YOLO11n...")

model = YOLO("yolo11n.pt")

images = [
    p for p in DATASET.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

images = sorted(images)[:20]

if not images:
    raise RuntimeError("No test images found.")

latencies = []

for index, image_path in enumerate(images):

    start = time.perf_counter()

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        device=DEVICE,
        half=False,
        save=True,
        project=str(OUTPUT),
        name="predictions",
        exist_ok=True,
        verbose=False
    )

    elapsed = (time.perf_counter() - start) * 1000

    latencies.append(elapsed)

    print(
        f"{index + 1}. {image_path.name} | "
        f"Latency: {elapsed:.2f} ms"
    )

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            print(
                f"   {class_name}: {confidence:.3f}"
            )

average_latency = sum(latencies) / len(latencies)
fps = 1000 / average_latency

print("\n========== BASELINE RESULTS ==========")
print("Model: YOLO11n")
print("Images tested:", len(images))
print(f"Average latency: {average_latency:.2f} ms")
print(f"Approximate FPS: {fps:.2f}")
print("Output directory:", OUTPUT / "predictions")
