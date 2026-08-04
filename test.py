import SimpleITK as sitk
import torch
import numpy as np


print("SimpleITK OK")
print("Torch:", torch.__version__)

print("GPU available:",
      torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

