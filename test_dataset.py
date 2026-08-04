from dataset import PICAI_Dataset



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



dataset=PICAI_Dataset(
    zip_paths,
    label_path
)



print(
    "Dataset length:",
    len(dataset)
)



x,y=dataset[0]


print(
    "Image shape:",
    x.shape
)


print(
    "Label:",
    y
)


print(
    "Image dtype:",
    x.dtype
)

