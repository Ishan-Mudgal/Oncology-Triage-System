# Oncology Triage System using Deep Learning

### IndiaCOM 2026 Published Research Projects

An **AI-driven oncology triage system** designed to assist in the **early classification of skin lesions** using deep learning. This repository contains the codebases, model architectures, and experimental implementations associated with two research papers presented and published at the **2026 13th International Conference on Computing for Sustainable Global Development (INDIACom)**.

This system is built to evaluate multiple convolutional, transformer-based, and metric-learning architectures to determine effective approaches for automated dermatological triage, prioritizing patient safety and clinical decision guardrails.

*   **Paper 1:** *An Advanced Imbalance-Aware Deep Representation Framework for Automated Skin Disease Analysis* ([IEEE Xplore](https://ieeexplore.ieee.org/document/11526148))
*   **Paper 2:** *Planner–Executor Architecture for Teledermatology Triage with Safety Guardrails (DermaSight-X)* ([IEEE Xplore](https://ieeexplore.ieee.org/document/11526130))

---

## Publications & Citations

If you build upon this work, use the dataset pipelines, or cite the architectures described here, please cite the following papers:

### 1. Imbalance-Aware Skin Disease Analysis
*   **Title:** An Advanced Imbalance-Aware Deep Representation Framework for Automated Skin Disease Analysis
*   **DOI:** [10.23919/INDIACom70271.2026.11526148](https://doi.org/10.23919/INDIACom70271.2026.11526148)
```bibtex
@INPROCEEDINGS{11526148,
  author={Bansal, Harshit and Mudgal, Ishan and Saxena, Tarush and Roy, Narendra and Kalyani, S. and Nair, Aditya Chandran},
  booktitle={2026 13th International Conference on Computing for Sustainable Global Development (INDIACom)}, 
  title={An Advanced Imbalance-Aware Deep Representation Framework for Automated Skin Disease Analysis}, 
  year={2026},
  pages={1-7},
  keywords={Skin Lesion Classification; Deep Learning; Transfer Learning; Class Imbalance; ADASYN; SMOTE; InceptionV3; HAM10000},
  doi={10.23919/INDIACom70271.2026.11526148}}
```

### 2. Planner–Executor Architecture (DermaSight-X)
*   **Title:** Planner–Executor Architecture for Teledermatology Triage with Safety Guardrails
*   **DOI:** [10.23919/INDIACom70271.2026.11526130](https://doi.org/10.23919/INDIACom70271.2026.11526130)
```bibtex
@INPROCEEDINGS{11526130,
  author={Saxena, Tarush and Reddy, Bonkur Harshith and Bansal, Harshit and Mudgal, Ishan and Devendiran, Ramkumar and Puralkar, Harshit},
  booktitle={2026 13th International Conference on Computing for Sustainable Global Development (INDIACom)}, 
  title={Planner–Executor Architecture for Teledermatology Triage with Safety Guardrails}, 
  year={2026},
  pages={1-7},
  keywords={Teledermatology; clinical decision support; safety-critical systems; planner-executor architecture; human-in-the-loop},
  doi={10.23919/INDIACom70271.2026.11526130}}
```

---

## Overview

Skin cancer is one of the most common forms of cancer worldwide, where early detection plays a crucial role in improving survival rates. However, access to dermatologists can be severely limited, especially in rural and under-resourced regions. 

This project proposes an **AI-based triage system** that assists in the preliminary classification of skin lesions using dermatoscopic images. By evaluating multiple deep learning architectures, the system determines their effectiveness in classifying skin lesions into clinically relevant categories. The goal is not to replace medical professionals but to provide **decision-support tools that help prioritize high-risk patients for clinical evaluation.**

---

## Dataset

The system is trained using the **HMNIST / HAM10000 dermatology dataset**, which contains labeled dermatoscopic images of skin lesions from the ISIC Challenge 2018. 

Each image belongs to one of the following **7 diagnostic categories**:

| Label | Lesion Type |
| :--- | :--- |
| **AKIEC** | Actinic Keratoses (327 samples) |
| **BCC** | Basal Cell Carcinoma (514 samples) |
| **BKL** | Benign Keratosis-like Lesions (1,099 samples) |
| **DF** | Dermatofibroma (115 samples) |
| **NV** | Melanocytic Nevi (6,705 samples) |
| **VASC** | Vascular Lesions (142 samples) |
| **MEL** | Melanoma (1,113 samples) |

*Note*: The dataset displays extreme class imbalance. For example, there are approximately 58 times more images of Melanocytic Nevi (NV) than Dermatofibroma (DF). Images are processed in **224×224 RGB format** for training experiments (scaled down from original 600×450 sizes to reduce computational cost).

---

## Core System Architecture

### 1. DermaSight-X: Safety-Aligned Planner-Executor Architecture

DermaSight-X decouples probabilistic machine learning perception from deterministic clinical decision authority to ensure clinical accountability and prevent catastrophic triage failures.

```
                          [ Patient Interface (Web/Mobile) ]
                                          |
                             [ Input Validation Layer ]
                                     /         \
                      (If Valid)    /           \   (If Invalid)
                                   /             \
                  [ Vision Executor ]           [ NLP Executor ] ----> [ Reject & Alert ]
             (ConvNeXt + Transformer)       (Schema-Constrained LLM)
                                   \             /
                                    \           /
                               [ Immutable Patient State ]
                                          |
                             [ Planner / Policy Engine ]
                                          |
                            [ Deterministic Safety Controller ]
                                     /         \
                      (Emergency)   /           \   (Non-Emergency)
                                   /             \
                   [ Clinician Review (HITL) ]   [ Auto-Triage Output ]
                                   \             /
                                    \           /
                            [ Final Triage Release (Release(P)) ]
                                          |
                              [ Audit & Traceability Log ]
```

*   **Intake & Perception Layer**: Enforces input validation. 
    *   *Vision Executor*: Integrates a ConvNeXt backbone for local texture features ($F_{cnn} = f_{ConvNeXt}(I)$) and a Transformer encoder (multi-head self-attention) for global morphology (asymmetry, color distribution). Categorical cross-entropy loss is optionally extended with Focal Loss to handle class imbalance. Explainability is supported via Grad-CAM saliency mapping.
    *   *NLP Executor*: Extracts structured clinical symptom attributes $s = f_{LLM}(T)$ using schema validation.
*   **Immutable Patient State Management**: Persists validated outputs in an append-only patient state structure $\mathcal{P} = \{s, \hat{y}, p_{max}, saliency, metadata\}$ ensuring traceability.
*   **Deterministic Safety Controller**: Evaluates triage policies and enforces red-flag safety rules $\mathcal{R}$:

    $$\text{Emergency}(\mathcal{P}) \iff \bigvee_{r_i \in \mathcal{R}} r_i(\mathcal{P}) = 1$$

*   **Human-in-the-Loop (HITL) Enforcement**: Urgent/Emergency cases route to a clinician review interface. Decisions are released only upon clinician authorization $H(\mathcal{P})$:

    $$\text{Release}(\mathcal{P}) \iff H(\mathcal{P}) = 1$$

*   **Audit & Traceability Layer**: Emits structured execution traces $\mathcal{L} = \bigcup_k \{ (\mathcal{P}_k, a_k, t_k) \}$ for post-hoc analysis.

---

### 2. InceptionV3 Deep Representation & ADASYN Pipeline

The winner model architecture evaluated in the first paper combines a transfer learning **InceptionV3** backbone with **ADASYN (Adaptive Synthetic Sampling)** to resolve the extreme class skew.

```
       [ Flattened Minority Feature Vectors ] ---> [ ADASYN Engine ]
                                                          |
                                           1. Calc Imbalance Ratio: r = N_min / N_maj
                                           2. Calc Synthetic Samples needed: G
                                           3. Compute local difficulty: r_i = Δ_i / k
                                           4. Generate synthetic samples: x_new
                                                          |
                                                          v
                                            [ Oversampled Dataset ]
                                                          |
                                                          v
                                            [ InceptionV3 Backbone ]
                                           (Parallel Convolution Blocks)
                                                          |
                                                          v
                                            [ Global Average Pooling ]
                                                          |
                                                          v
                                            [ Dense Layer + Dropout (0.4) ]
                                                          |
                                                          v
                                            [ Softmax Classification ]
```

#### InceptionV3 Architecture Details
InceptionV3 utilizes factorized multi-scale convolutional blocks with parallel filter sizes ($1 \times 1$, $3 \times 3$, and $5 \times 5$ convolutions) and bottleneck layers. This design increases the representational capacity of the model, allowing it to capture visual features of varying scales, which is critical for skin lesions of different shapes and sizes.
*   **Layer Customization**: The InceptionV3 backbone was frozen to preserve pre-trained ImageNet weights. The network was extended with a **Global Average Pooling 2D (GAP)** layer, followed by a dense classifier layer and a **Dropout (0.4)** regularization layer to prevent overfitting.

#### ADASYN & SMOTE Oversampling
*   **ADASYN**: Estimates the learning difficulty of each minority sample by checking its local neighborhood composition. Minority samples surrounded by more majority class samples are assigned a higher number of synthetic samples:

    $$r_i = \frac{\Delta_i}{k}$$

    $$\hat{r}_i = \frac{r_i}{\sum r_j}$$

    $$g_i = \hat{r}_i \times G$$

    $$x_{new} = x_i + \lambda(x_{zi} - x_i), \quad \lambda \in (0, 1)$$

    This forces the model to focus on learning hard-to-classify samples located near decision boundaries.
*   **SMOTE**: Operates in feature space by generating new data points using linear interpolation between minority samples and their $k$-nearest neighbors:

    $$x_{new} = x_i + \lambda (x_{zi} - x_i)$$

#### Training Setup
*   **Optimizer**: Adam with an initial learning rate of **0.001**.
*   **Batch Size**: 32.
*   **Epochs**: 25–40.
*   **Callbacks**: 
    *   `EarlyStopping` with a patience of 3 epochs monitoring validation loss.
    *   `ReduceLROnPlateau` reducing the learning rate by a factor of 0.1 if the validation accuracy did not improve for 3 consecutive epochs.

---

## Codebase & Notebook Implementation

### 1. NLP symptom prediction: [Disease predictor using random forest.ipynb](file:///home/ishan/Oncology-Triage-System/Disease%20predictor%20using%20random%20forest.ipynb)
Implements the symptom-based classification module used by the triage controller:
*   Standardizes symptom columns from the symptoms dataset into snake_case.
*   Generates a binary feature matrix matching 132 unique symptom keys.
*   Trains a `RandomForestClassifier` with 100 estimators, reaching a test accuracy of **100%**.
*   Saves the model and encoders (`rf_symptom_only_model.joblib`, `disease_label_encoder.pkl`, `symptom_features.pkl`) for integration.

### 2. Dermatological Perception Zoo: [ViT and Siamese.ipynb](file:///home/ishan/Oncology-Triage-System/ViT%20and%20Siamese.ipynb)
Implements all deep learning pipelines for image-based lesion classification:
*   **Baseline CNN**: Multi-layer convolutional architecture with batch normalization and max-pooling blocks.
*   **Transfer Learning models**: Custom freeze-and-extend implementations using Keras Applications for **ResNet50V2**, **Xception**, and **InceptionV3**.
*   **Vision Transformer (ViT)**: Custom model using `keras_cv.models.ViTDetBackbone` (86.5M total parameters, 67.5k trainable when backbone is frozen) mapping inputs of shape `(224, 224, 3)`. Optimized with Adam and Sparse Categorical Crossentropy, yielding **90.9%** validation accuracy.
*   **Siamese Network**: Custom `SiameseGenerator` creating positive and negative image pairs. Builds a dual-input model calculating Euclidean distance over twin embeddings.

---

## Experimental Results & Benchmarks

### 1. Model Balancing Comparison (SMOTE vs ADASYN)
The comparative training and testing accuracies achieved under both oversampling pipelines:

| Model Architecture | SMOTE Train Acc | SMOTE Test Acc | ADASYN Train Acc | ADASYN Test Acc |
| :--- | :---: | :---: | :---: | :---: |
| **Simple CNN** | 97.47% | 86.24% | 98.81% | **87.94%** |
| **ResNet50V2** | 80.29% | 79.76% | 93.11% | 86.66% |
| **InceptionV3** | 97.04% | 75.53% | 99.84% | **85.27%** |
| **Xception** | 99.71% | 89.41% | 96.76% | 81.09% |

#### Generalization Analysis (Peak Accuracy vs. Real-World Robustness)
Although the Simple CNN achieved the highest testing accuracy (87.94%), analysis of its learning curves revealed severe overfitting. In real-world validation using an unfiltered melanoma image retrieved from Google Search:
*   The **Simple CNN misclassified** the image.
*   The **InceptionV3 + ADASYN model correctly classified** the lesion as Melanoma with **100% confidence**.
This confirms that ADASYN provides more stable learning and faster generalization for minority classes compared to SMOTE, making InceptionV3 + ADASYN the most robust deployable classifier.

### 2. Triage System Performance
Comparative benchmark of DermaSight-X against other clinical/image-only models:

| Method / Architecture | Modality | Accuracy (%) | Emergency Recall | Decision Governance |
| :--- | :---: | :---: | :---: | :---: |
| Esteva et al. | Image | 72.1% | - | None |
| Tschandl et al. | Image | 85.0% | - | Human-AI Collaboration |
| Choy et al. | Image | 84.2% | - | None |
| Hybrid CNN-Transformer | Image | 87.2% | 95.1% | None |
| LLM-CDSS | Text | 82.4% | 92.7% | Heuristic / Rule-based |
| **DermaSight-X (Ours)** | **Image + Text** | **89.6%** | **100.0%** | **Deterministic Clinical Guardrail** |

---

## Data Preprocessing Pipeline

The raw dataset underwent several preprocessing steps:
1.  **Image Extraction**: Extracted image pixels from CSV files and mapped them to diagnostic category labels.
2.  **Normalization**: Flat pixel values were mapped to floats in the range $[0, 1]$.
3.  **Label Encoding**: Labels were encoded into categorical indices for classification.
4.  **Dataset Balancing**: Oversampling using SMOTE and ADASYN was applied after the images went through initial scaling.

---

## Methodology Workflow

The training and evaluation pipeline follows these steps:
1.  Load dataset and separate image pixels and clinical labels.
2.  Preprocess images (normalize pixel values and scale to 224x224).
3.  Apply ADASYN/SMOTE oversampling to training sets to balance minority classes.
4.  Train deep learning models (baseline CNN, ResNet50V2, Xception, InceptionV3, ViT).
5.  Optimize models using early stopping, ReduceLROnPlateau, and triplet/crossentropy loss.
6.  Perform manual validation using out-of-distribution internet-sourced images to evaluate real-world generalization.

---

## Technologies Used

*   **Python**
*   **TensorFlow / Keras** (Custom architectures, transfer learning, and KerasCV vision transformers)
*   **PyTorch** (Metric embedding and Transformer encoder pipelines)
*   **Scikit-Learn** (Random Forest, SMOTE & ADASYN data-handling pipelines)
*   **Joblib** (Model persistence and validation pipelines)
*   **NumPy, Pandas, Matplotlib**

---

## Project Structure

```
Oncology-Triage-System
│
├── dataset/                                   # HAM10000 lesion dataset
├── symptoms dataset/                          # Clinical symptom severity mappings
│
├── notebooks/
│   ├── Disease predictor using random forest.ipynb  # Symptom-only NLP classifier
│   └── ViT and Siamese.ipynb                  # Deep learning models (ViT, ResNet, Siamese)
│
├── models/                                    # Serialized classifier files
│   ├── rf_symptom_only_model.joblib
│   ├── disease_label_encoder.pkl
│   └── symptom_features.pkl
│
├── papers/                                    # Published research documents
│   ├── Advanced Imbalanced.pdf                # Imbalance-Aware paper
│   └── IndiaCom.pdf                           # DermaSight-X paper
│
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Potential Applications

This triage system can be used for:
*   **Preliminary Dermatological Screening**: Supporting remote health workers in identifying high-risk cases.
*   **Clinical Triage Support**: Assisting hospital triage units in prioritizing consultations.
*   **Telemedicine Platforms**: Providing safe, auditable, and automated triage suggestions prior to clinical consults.
*   **Research in Medical Computer Vision**: Benchmarking balancing methodologies for highly skewed datasets.

---

## Future Work

*   **High-Resolution Image Training**: Training models on raw 600x450 resolution images without downscaling.
*   **Lesion Segmentation Integration**: Integrating architectures (like U-Net) to segment skin lesion boundaries before classification.
*   **Tele-Triage Web Deployment**: Deploying DermaSight-X as a stateful, web-based triage platform.
*   **Clinical Metadata Fusion**: Fusing clinical history (patient age, sex, lesion history) with image embeddings to improve classification.

---

## Disclaimer
This triage system is intended **for research and educational purposes only**. The models are designed as decision support tools and are not replacements for professional medical diagnosis or consultation.
