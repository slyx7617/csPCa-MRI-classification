import torch

from dataset import PICAI_Dataset

from model import CNN3D



dataset = PICAI_Dataset(

    "/data/library/open-datasets/PI-CAI/picai_public_images_fold0.zip",

    "/data/library/open-datasets/PI-CAI/picai_labels/clinical_information/marksheet.csv"

)



x,y = dataset[0]


x = x.unsqueeze(0)


print("input:")
print(x.shape)



model = CNN3D()


out = model(x)


print("output:")
print(out.shape)

