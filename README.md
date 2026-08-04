# csPCa-MRI-classification

## 基于混合多视角MRI的csPCa分类

Classification of clinically significant prostate cancer (csPCa) based on multi-view MRI using deep learning.


## 1. Project Overview

This project aims to build a deep learning baseline model for clinically significant prostate cancer (csPCa) classification using multi-parametric prostate MRI.

The project is based on the public PI-CAI prostate MRI dataset.

The task is formulated as a binary classification problem:

- YES: csPCa positive
- NO: csPCa negative


---

## 2. Dataset

Dataset:

PI-CAI public prostate MRI dataset


Input MRI modalities:

- T2-weighted MRI (T2W)
- Apparent Diffusion Coefficient (ADC)
- High b-value MRI (HBV)


Dataset scale:

- 1500 patients
- 5 image folds
- Binary classification task


Label file:

marksheet.csv



---

## 3. Methodology

The current baseline pipeline:



Multi-view MRI

    ↓

Dataset preprocessing

    ↓

3D CNN feature extraction

    ↓

Binary classification

    ↓

csPCa prediction



Three MRI modalities are combined as three input channels:



Channel 1: T2W

Channel 2: ADC

Channel 3: HBV



---

## 4. Model

Current baseline model:


3D CNN



Reason:

MRI data contains three-dimensional spatial information.

3D CNN can preserve volumetric features compared with traditional 2D CNN.


Input:


3 × 32 × 128 × 128



Output:


0: NO csPCa

1: YES csPCa



---

## 5. Experimental Environment

Hardware:


NVIDIA CUDA GPU



Framework:


PyTorch



Main dependencies:


Python 3.10

PyTorch

CUDA

SimpleITK

NumPy

Pandas

Scikit-learn

Matplotlib



---

## 6. Project Structure



csPCa-MRI-classification

│
├── dataset.py
│ MRI dataset loading and preprocessing
│
├── model.py
│ 3D CNN model definition
│
├── train.py
│ Baseline model training
│
├── train_focal.py
│ Focal Loss optimization experiment
│
├── evaluate.py
│ Model evaluation and ROC analysis
│
├── split.py
│ Train/validation dataset split
│
├── test_dataset.py
│ Dataset pipeline verification
│
├── README.md
│ Project documentation
│
└── .gitignore



---

## 7. Current Baseline Experiment


Dataset:


PI-CAI



Number of cases:


1500 patients



Dataset split:



Training set:

1200 cases

Validation set:

300 cases



Model:


3D CNN



Input:


T2W + ADC + HBV



Training objective:


Binary classification of csPCa



Evaluation metrics:

- Accuracy
- Sensitivity
- Specificity
- AUC
- ROC curve


---

## 8. Data Processing


Because the server environment does not have unzip permission, the dataset is directly read from zip files using Python.


Processing pipeline:



MRI zip files

    ↓

Read mha files

    ↓

Intensity normalization

    ↓

Resize MRI volume

    ↓

Combine three modalities

    ↓

PyTorch tensor

    ↓

Model training



---

## 9. Current Research Progress


Completed:


- PI-CAI dataset loading
- Multi-modal MRI preprocessing
- 3D CNN baseline construction
- GPU accelerated training
- Validation evaluation pipeline


Current baseline:



3D CNN + T2W/ADC/HBV early fusion



---

## 10. Future Work


Possible improvements:


### Data Processing

- Prostate ROI cropping
- Segmentation-based preprocessing
- Data augmentation


### Model Optimization

- 3D ResNet
- DenseNet
- Vision Transformer (ViT)


### Multi-modal Fusion

Future exploration:


- Early fusion
- Late fusion
- Attention-based fusion


### Training Optimization

- Class-balanced loss
- Focal Loss
- Hyperparameter optimization


---

## 11. Project Goal


The goal of this project is to investigate deep learning methods for clinically significant prostate cancer classification using multi-view MRI information.


Future research will focus on:

- improving classification performance
- exploring different fusion strategies
- comparing different deep learning architectures


