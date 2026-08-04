import torch
import torch.nn as nn

from torch.utils.data import DataLoader,Subset

import numpy as np

from dataset import PICAI_Dataset

from model import CNN3D



# =====================
# GPU
# =====================

device=torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


print(
    "Using device:",
    device
)


if torch.cuda.is_available():

    print(
        torch.cuda.get_device_name(0)
    )



# =====================
# 路径
# =====================


zip_paths=[

"/data/library/open-datasets/PI-CAI/picai_public_images_fold0.zip",

"/data/library/open-datasets/PI-CAI/picai_public_images_fold1.zip",

"/data/library/open-datasets/PI-CAI/picai_public_images_fold2.zip",

"/data/library/open-datasets/PI-CAI/picai_public_images_fold3.zip",

"/data/library/open-datasets/PI-CAI/picai_public_images_fold4.zip"

]



label_path=(

"/data/library/open-datasets/PI-CAI/"

"picai_labels/clinical_information/"

"marksheet.csv"

)



# =====================
# dataset
# =====================


dataset=PICAI_Dataset(
    zip_paths,
    label_path
)



print(
    "Total dataset:",
    len(dataset)
)



train_idx=np.load(
    "train_indices.npy"
)


val_idx=np.load(
    "val_indices.npy"
)



train_dataset=Subset(
    dataset,
    train_idx
)



val_dataset=Subset(
    dataset,
    val_idx
)



print(
    "Train:",
    len(train_dataset)
)


print(
    "Validation:",
    len(val_dataset)
)



train_loader=DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0
)


val_loader=DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)



# =====================
# model
# =====================


model=CNN3D()

model.to(device)



# =====================
# loss
# =====================


labels=[]


for i in train_idx:

    _,y=dataset[i]

    labels.append(
        y.item()
    )


labels=np.array(labels)



count=np.bincount(
    labels
)



weight=torch.tensor(
    [
        1/count[0],
        1/count[1]
    ],
    dtype=torch.float32
).to(device)



criterion=nn.CrossEntropyLoss(
    weight=weight
)



optimizer=torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)



# =====================
# train
# =====================


epochs=20

best_acc=0



for epoch in range(epochs):


    model.train()


    total_loss=0

    correct=0

    total=0



    for images,labels in train_loader:


        images=images.to(device)

        labels=labels.to(device)



        optimizer.zero_grad()



        outputs=model(images)



        loss=criterion(
            outputs,
            labels
        )


        loss.backward()

        optimizer.step()



        total_loss+=loss.item()



        _,pred=torch.max(
            outputs,
            1
        )



        correct+=(pred==labels).sum().item()

        total+=labels.size(0)



    train_acc=100*correct/total



    # validation

    model.eval()


    val_correct=0

    val_total=0



    with torch.no_grad():

        for images,labels in val_loader:


            images=images.to(device)

            labels=labels.to(device)



            outputs=model(images)



            _,pred=torch.max(
                outputs,
                1
            )


            val_correct+=(pred==labels).sum().item()

            val_total+=labels.size(0)



    val_acc=100*val_correct/val_total



    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss:{total_loss/len(train_loader):.4f} "
        f"Train Acc:{train_acc:.2f}% "
        f"Val Acc:{val_acc:.2f}%"
    )



    if val_acc>best_acc:


        best_acc=val_acc


        torch.save(
            model.state_dict(),
            "best_model.pth"
        )


        print(
            "Best model saved!"
        )



print(
    "Training finished!"
)


print(
    "Best validation accuracy:",
    best_acc
)


