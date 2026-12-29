
from pathlib import Path
import torch
import ultralytics
from ultralytics import YOLO


def main():

    ROOT = Path(__file__).resolve().parents[1]

    DATA_YAML = ROOT / "dataset" / "PPE" / "data.yaml"
    RUNS = ROOT / "runs"

    print("========== YOLO11N TRAINING ==========")

    print("Ultralytics:", ultralytics.__version__)
    print("PyTorch:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading pretrained YOLO11n...")

    model = YOLO("yolo11n.pt")

    print("\nStarting PPE model fine-tuning...")

    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        optimizer="auto",
        patience=15,
        amp=True,
        project=str(RUNS),
        name="ppe_yolo11n",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
        seed=42
    )

    print("\n========== TRAINING COMPLETED ==========")

    print("Best model:", RUNS / "ppe_yolo11n" / "weights" / "best.pt")
    print("Last model:", RUNS / "ppe_yolo11n" / "weights" / "last.pt")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
