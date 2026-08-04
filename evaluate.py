import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    roc_curve
)

import matplotlib.pyplot as plt


from dataset import PICAI_Dataset
from model import CNN3D



# =====================
# GPU
# =====================

device=torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


print("Using device:",device)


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



val_idx=np.load(
    "val_indices.npy"
)



val_dataset=Subset(
    dataset,
    val_idx
)



print(
    "Validation size:",
    len(val_dataset)
)



loader=DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)



# =====================
# model
# =====================


model=CNN3D()


model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device
    )
)


model.to(device)


model.eval()



# =====================
# prediction
# =====================


all_labels=[]

all_preds=[]

all_probs=[]



with torch.no_grad():


    for images,labels in loader:


        images=images.to(device)


        outputs=model(images)



        probs=F.softmax(
            outputs,
            dim=1
        )



        preds=torch.argmax(
            probs,
            dim=1
        )



        all_labels.extend(
            labels.numpy()
        )


        all_preds.extend(
            preds.cpu().numpy()
        )


        # cancer probability

        all_probs.extend(
            probs[:,1]
            .cpu()
            .numpy()
        )



# numpy

y_true=np.array(
    all_labels
)


y_pred=np.array(
    all_preds
)


y_prob=np.array(
    all_probs
)



# =====================
# metrics
# =====================


accuracy=accuracy_score(
    y_true,
    y_pred
)



# confusion matrix

TP=np.sum(
    (y_true==1)&(y_pred==1)
)


TN=np.sum(
    (y_true==0)&(y_pred==0)
)


FP=np.sum(
    (y_true==0)&(y_pred==1)
)


FN=np.sum(
    (y_true==1)&(y_pred==0)
)



sensitivity=TP/(TP+FN+1e-8)


specificity=TN/(TN+FP+1e-8)



auc=roc_auc_score(
    y_true,
    y_prob
)



print("====================")

print(
    "Accuracy:",
    accuracy
)


print(
    "Sensitivity:",
    sensitivity
)


print(
    "Specificity:",
    specificity
)


print(
    "AUC:",
    auc
)


print("====================")



# =====================
# ROC
# =====================


fpr,tpr,_=roc_curve(
    y_true,
    y_prob
)


plt.figure(
    figsize=(6,6)
)


plt.plot(
    fpr,
    tpr
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC curve"
)


plt.grid()


plt.savefig(
    "ROC_curve.png",
    dpi=300
)


print(
    "ROC saved"
)

