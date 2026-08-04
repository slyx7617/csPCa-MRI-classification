import torch
import torch.nn as nn


class CNN3D(nn.Module):

    def __init__(self,num_classes=2):

        super().__init__()


        self.features = nn.Sequential(

            nn.Conv3d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm3d(32),

            nn.ReLU(),

            nn.MaxPool3d(2),


            nn.Conv3d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm3d(64),

            nn.ReLU(),

            nn.MaxPool3d(2),



            nn.Conv3d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm3d(128),

            nn.ReLU(),

            nn.AdaptiveAvgPool3d(1)

        )



        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128,
                num_classes
            )

        )



    def forward(self,x):

        x=self.features(x)

        x=self.classifier(x)

        return x


