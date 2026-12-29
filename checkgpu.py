
import torch
import cv2
import ultralytics

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("CUDA Version:", torch.version.cuda)

print("OpenCV Version:", cv2.__version__)
print("Ultralytics Version:", ultralytics.__version__)
