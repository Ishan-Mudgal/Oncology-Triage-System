# Oncology Triage System using Deep Learning

### IndiaCOM 2026 Research Project

An **AI-driven oncology triage system** designed to assist in the
**early classification of skin lesions** using deep learning. The
project evaluates multiple convolutional and transformer-based
architectures to determine effective approaches for **automated
dermatological triage**.

This work was developed as part of research presented at the **IndiaCOM
2026 International Conference on Computing for Sustainable Global
Development**.

------------------------------------------------------------------------

## Overview

Skin cancer is one of the most common forms of cancer worldwide. Early
detection plays a crucial role in improving survival rates. However,
access to dermatologists can be limited, especially in rural and
under-resourced regions.

This project proposes an **AI-based triage system** that can assist in
preliminary classification of skin lesions using dermatoscopic images.

The system evaluates multiple deep learning architectures to determine
their effectiveness in classifying skin lesions into clinically relevant
categories.

The goal is not to replace medical professionals but to provide
**decision-support tools that can help prioritize patients for clinical
evaluation.**

------------------------------------------------------------------------

## Dataset

The system is trained using the **HMNIST / HAM10000 dermatology
dataset**, which contains labeled dermatoscopic images of skin lesions.

Each image belongs to one of the following **7 diagnostic categories**:

  Label   Lesion Type
  ------- -------------------------------
  AKIEC   Actinic Keratoses
  BCC     Basal Cell Carcinoma
  BKL     Benign Keratosis-like Lesions
  DF      Dermatofibroma
  NV      Melanocytic Nevi
  VASC    Vascular Lesions
  MEL     Melanoma

Images were processed in **28×28 RGB format** for training experiments.

------------------------------------------------------------------------

## System Architecture

The project explores multiple deep learning architectures to compare
performance in dermatological image classification.

### Models Implemented

-   Basic Convolutional Neural Network (CNN)
-   CNN with Batch Normalization
-   Residual Network (ResNet-inspired architecture)
-   InceptionV3 Transfer Learning
-   Vision Transformer (ViT)
-   Siamese Network for similarity-based classification

Each architecture was trained and evaluated to analyze performance
differences in **medical image classification tasks**.

------------------------------------------------------------------------

## Data Preprocessing

The dataset underwent several preprocessing steps before training:

-   Image extraction from dataset CSV
-   Pixel normalization
-   Label encoding
-   Dataset balancing analysis
-   Visualization of representative samples per class

These steps ensure that the models receive **clean and structured input
data**.

------------------------------------------------------------------------

## Methodology

The training pipeline follows these steps:

1.  Load dataset and separate image pixels and labels
2.  Perform dataset visualization and label analysis
3.  Preprocess images and normalize pixel values
4.  Train multiple deep learning architectures
5.  Evaluate model performance on classification tasks
6.  Compare architectures for triage suitability

The experimental setup allows benchmarking between **CNN-based and
transformer-based models**.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   TensorFlow / Keras
-   PyTorch (for transformer models)
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn

These libraries were used for data processing, visualization, and deep
learning model development.

------------------------------------------------------------------------

## Project Structure

    oncology-triage-system
    │
    ├── dataset/
    │   └── skin lesion dataset
    │
    ├── notebooks/
    │   └── ViT and Siamese.ipynb
    │
    ├── models/
    │   ├── CNN
    │   ├── ResNet
    │   ├── InceptionV3
    │   ├── VisionTransformer
    │   └── SiameseNetwork
    │
    ├── preprocessing/
    │   └── dataset preprocessing scripts
    │
    └── README.md

------------------------------------------------------------------------

## Potential Applications

This system can be used for:

-   Preliminary dermatological screening
-   Clinical triage support systems
-   Telemedicine platforms
-   AI-assisted medical diagnostics
-   Research in medical computer vision

Such systems may help **prioritize high-risk cases for dermatological
consultation.**

------------------------------------------------------------------------

## Future Work

Possible improvements to the system include:

-   Using higher resolution dermatoscopic images
-   Training on larger dermatology datasets
-   Integrating segmentation models
-   Deploying as a web-based triage platform
-   Incorporating clinical metadata alongside images

These extensions could significantly improve real-world applicability.

------------------------------------------------------------------------

## Conference

This work was prepared for presentation at:

**IndiaCOM 2026 -- International Conference on Computing for Sustainable
Global Development**

------------------------------------------------------------------------

## Disclaimer

This system is intended **for research and educational purposes only**.
It is not a replacement for professional medical diagnosis.
