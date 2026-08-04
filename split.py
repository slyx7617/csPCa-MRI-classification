import numpy as np

from dataset import PICAI_Dataset



# ======================
# 五个zip路径
# ======================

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



# ======================
# dataset
# ======================


dataset=PICAI_Dataset(
    zip_paths,
    label_path
)



length=len(dataset)


print(
    "Total dataset:",
    length
)



# ======================
# 固定随机划分
# ======================


indices=np.arange(length)


np.random.seed(42)


np.random.shuffle(indices)



train_size=int(
    length*0.8
)



train_indices=indices[:train_size]


val_indices=indices[train_size:]



np.save(
    "train_indices.npy",
    train_indices
)



np.save(
    "val_indices.npy",
    val_indices
)



print(
    "Train:",
    len(train_indices)
)



print(
    "Validation:",
    len(val_indices)
)

