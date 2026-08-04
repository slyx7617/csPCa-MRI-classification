import zipfile
import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset

import SimpleITK as sitk

import tempfile
import os

import torch.nn.functional as F



class PICAI_Dataset(Dataset):

    def __init__(
        self,
        zip_paths,
        label_path,
        transform=None
    ):


        # 打开5个zip

        self.zips = []

        for path in zip_paths:

            self.zips.append(
                zipfile.ZipFile(path)
            )


        self.labels = pd.read_csv(
            label_path
        )


        # 只保留有标签病例

        self.labels = self.labels[
            self.labels["case_csPCa"].isin(
                ["YES","NO"]
            )
        ]


        self.patient_ids = (
            self.labels["patient_id"]
            .astype(str)
            .tolist()
        )


        self.transform = transform


        print(
            "Matched patients:",
            len(self.patient_ids)
        )



    def __len__(self):

        return len(
            self.patient_ids
        )



    # ======================
    # 从5个zip中寻找文件
    # ======================

    def read_mha_from_zip(
        self,
        filename
    ):


        data=None


        for z in self.zips:

            if filename in z.namelist():

                data=z.read(
                    filename
                )

                break



        if data is None:

            raise FileNotFoundError(
                f"{filename} not found"
            )



        # 写临时文件

        with tempfile.NamedTemporaryFile(
            suffix=".mha",
            delete=False
        ) as f:

            f.write(
                data
            )

            temp_path=f.name



        image=sitk.ReadImage(
            temp_path
        )


        array=sitk.GetArrayFromImage(
            image
        )


        os.remove(
            temp_path
        )


        return array



    def normalize(
        self,
        img
    ):


        img=img.astype(
            np.float32
        )


        img=(
            img-img.mean()
        )/(
            img.std()+1e-8
        )


        return img



    def resize(
        self,
        img
    ):


        img=torch.tensor(
            img,
            dtype=torch.float32
        )


        img=img.unsqueeze(0).unsqueeze(0)



        img=F.interpolate(
            img,
            size=(
                32,
                128,
                128
            ),
            mode="trilinear",
            align_corners=False
        )


        return img.squeeze()



    def __getitem__(
        self,
        index
    ):


        patient_id=self.patient_ids[index]


        row=self.labels[
            self.labels.patient_id
            ==
            int(patient_id)
        ].iloc[0]



        study_id=str(
            row.study_id
        )



        base=(
            f"{patient_id}/"
            f"{patient_id}_{study_id}"
        )



        t2w_path=base+"_t2w.mha"

        adc_path=base+"_adc.mha"

        hbv_path=base+"_hbv.mha"



        # 三个模态

        t2w=self.read_mha_from_zip(
            t2w_path
        )


        adc=self.read_mha_from_zip(
            adc_path
        )


        hbv=self.read_mha_from_zip(
            hbv_path
        )



        # normalize + resize


        t2w=self.resize(
            self.normalize(t2w)
        )


        adc=self.resize(
            self.normalize(adc)
        )


        hbv=self.resize(
            self.normalize(hbv)
        )



        image=torch.stack(
            [
                t2w,
                adc,
                hbv
            ],
            dim=0
        )



        label=1 if row.case_csPCa=="YES" else 0



        return (
            image,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )

