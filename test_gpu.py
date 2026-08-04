import torch


print("torch version:")
print(torch.__version__)


print("cuda available:")
print(torch.cuda.is_available())


if torch.cuda.is_available():

    print("GPU:")
    print(torch.cuda.get_device_name(0))

