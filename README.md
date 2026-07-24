# Rice Leaf Disease Classification with CNN

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.12-red)](https://keras.io/)

A **Convolutional Neural Network (CNN)** built with TensorFlow/Keras to classify rice leaf diseases from images. This project uses the **Paddy Disease Classification** dataset from Kaggle.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Author](#author)

---

## Overview

Rice is a staple crop worldwide, and early detection of leaf diseases is critical for preventing yield loss. This project applies deep learning to classify **10 rice disease categories** from leaf images.

**Key highlights:**
- Dataset of **10,407 images** across 10 disease classes
- Custom CNN with 4 convolutional blocks
- Image data pipeline using `tf.keras.utils.image_dataset_from_directory`
- EarlyStopping callback to prevent overfitting

---

## Dataset

- **Source:** [Paddy Disease Classification - Kaggle](https://www.kaggle.com/competitions/paddy-disease-classification/data)
- **Training images:** 10,407
- **Image size:** 224 × 224 × 3 (RGB)
- **Classes (10):**

| Class                    | Type                |
|--------------------------|---------------------|
| bacterial_leaf_blight    | Bacterial disease   |
| bacterial_leaf_streak    | Bacterial disease   |
| bacterial_panicle_blight | Bacterial disease   |
| blast                    | Fungal disease      |
| brown_spot               | Fungal disease      |
| dead_heart               | Pest damage         |
| downy_mildew             | Fungal disease      |
| hispa                    | Pest damage         |
| normal                   | Healthy             |
| tungro                   | Viral disease       |

---

## Project Structure

```
Rice_Leaf_Disease_Classification/
├── data/
│   └── data.md                      # Link to Kaggle dataset
├── Rice Disease Classification.ipynb  # Main notebook
├── requirements.txt                  # Dependencies
└── README.md                        # Project documentation
```

---

## Pipeline

1. **Import Libraries** — TensorFlow/Keras, Pandas, NumPy, Matplotlib, Seaborn
2. **Data Loading** — Load images via `image_dataset_from_directory`
3. **Exploratory Data Analysis** — Class distribution, variety analysis, age distribution
4. **Preprocessing** — Normalization (Rescaling 1/255), caching, prefetching
5. **Model Building** — Sequential CNN with 4 Conv2D + MaxPooling2D blocks
6. **Compilation** — Adam optimizer, SparseCategoricalCrossentropy loss
7. **Training** — Up to 100 epochs with EarlyStopping (patience=30)
8. **Evaluation** — Loss and accuracy curves for train/validation

---

## Model Architecture

| Layer              | Output Shape    | Parameters |
|--------------------|-----------------|------------|
| Conv2D (128, 3×3)  | (222, 222, 128) | 3,584      |
| MaxPooling2D       | (111, 111, 128) | 0          |
| Conv2D (64, 3×3)   | (109, 109, 64)  | 73,792     |
| MaxPooling2D       | (54, 54, 64)    | 0          |
| Conv2D (32, 3×3)   | (52, 52, 32)    | 18,464     |
| MaxPooling2D       | (26, 26, 32)    | 0          |
| Conv2D (16, 3×3)   | (24, 24, 16)    | 4,624      |
| MaxPooling2D       | (12, 12, 16)    | 0          |
| Flatten            | 2,304           | 0          |
| Dropout (0.25)     | 2,304           | 0          |
| Dense (128, ReLU)  | 128             | 295,040    |
| Dense (10, Softmax)| 10              | 1,290      |

**Total params:** ~396,794

---

## Results

| Metric            | Score  |
|-------------------|--------|
| Training Accuracy | ~42%   |
| Validation Accuracy | ~30%  |

**Note:** The model currently shows signs of training instability (loss explosion). This is an **active work-in-progress** — further tuning of learning rate, normalization strategy, and architecture is needed to improve convergence.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/hmudassir865/Rice_Leaf_Disease_Classification.git
cd Rice_Leaf_Disease_Classification

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

Download the dataset from [Kaggle](https://www.kaggle.com/competitions/paddy-disease-classification/data) and place the `train_images` folder inside the `data/` directory.

---

## Usage

```bash
jupyter notebook "Rice Disease Classification.ipynb"
```

Run all cells sequentially. The notebook will:
- Load images from `data/train_images/`
- Display sample images and class distribution
- Build and train the CNN model
- Plot training/validation loss and accuracy curves

---

## Author

**Mudassir Hussain**

[![Email](https://img.shields.io/badge/Email-hmudassir865%40gmail.com-red)](mailto:hmudassir865@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-hmudassir865-black)](https://github.com/hmudassir865)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mudassir%20Hussain-blue)](https://www.linkedin.com/in/mudassir-hussain-877347207/)
