# Brain Tumor Classification Using Convolutional Neural Networks

A deep learning-based brain MRI classification project that classifies MRI images into four categories: **Glioma, Meningioma, No Tumor, and Pituitary**. The project combines dataset curation, duplicate detection, custom Convolutional Neural Networks (CNNs), model evaluation, and a Flask-based web application for image classification.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [Dataset Description](#dataset-description)
- [Data Preprocessing and Leakage Prevention](#data-preprocessing-and-leakage-prevention)
- [Model Architectures](#model-architectures)
- [Experimental Approach](#experimental-approach)
- [Model Performance](#model-performance)
- [Web Application](#web-application)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)

---

## Project Overview

Brain tumors can exhibit variations in size, shape, location, and appearance in Magnetic Resonance Imaging (MRI) scans. This project explores the application of Convolutional Neural Networks to automate the classification of brain MRI images into four categories.

The project follows a structured machine learning workflow, beginning with dataset inspection and duplicate detection, followed by image preprocessing, CNN development, model training, evaluation, and web application integration.

Two custom CNN architectures were implemented and evaluated:

- **Base CNN:** A three-block convolutional neural network used as the baseline architecture.
- **Tuned CNN:** An improved architecture incorporating Batch Normalization, an expanded dense layer, and a reduced learning rate.

The selected Tuned CNN achieved **95.51% accuracy on the cleaned independent test set** and was integrated into a local Flask web application.

## Objectives

- Develop a four-class brain MRI classification system.
- Identify duplicate images and reduce potential data leakage between training, validation, and testing datasets.
- Implement and compare two custom CNN architectures.
- Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrices.
- Investigate the effect of training configuration, regularization, and checkpoint selection.
- Develop a web interface for uploading MRI images and displaying model predictions.

## Key Features

- Four-class MRI image classification.
- Dimension-aware SHA-256 hashing of decoded RGB image content.
- Non-destructive duplicate detection and filtering.
- Stratified training and validation splitting.
- Zero pixel-hash overlap across training, validation, and test sets.
- Comparative evaluation of Base CNN and Tuned CNN.
- Early Stopping and Model Checkpointing.
- Flask-based image upload and prediction interface.
- In-memory image preprocessing without permanent upload storage.
- Four-class softmax model-score visualization.
- Input validation and error handling.

---

## Dataset Description

The project uses a brain MRI dataset organized into two main directories:

- `Training`
- `Testing`

Each directory contains four class folders:

| Class | Description |
|---|---|
| Glioma | MRI images categorized as glioma |
| Meningioma | MRI images categorized as meningioma |
| No Tumor | MRI images without a tumor |
| Pituitary | MRI images categorized as pituitary tumors |

### Dataset Distribution

The original dataset contained **7,023 images**.

| Dataset | Number of Images |
|---|---:|
| Original Training Set | 5,712 |
| Original Testing Set | 1,311 |
| **Total** | **7,023** |

After duplicate detection and filtering, 6,597 unique images were retained for model development and evaluation.

| Dataset | Number of Images |
|---|---:|
| Training | 4,404 |
| Validation | 1,101 |
| Independent Testing | 1,092 |
| **Total Retained** | **6,597** |

All original image files were preserved. Duplicate filtering was performed on the working DataFrames rather than by deleting or modifying the source images.

---

## Data Preprocessing and Leakage Prevention

A significant part of this project involved identifying duplicate images that could potentially introduce data leakage.

### Duplicate Detection

A dimension-aware SHA-256 hashing approach was implemented using:

- Image dimensions (width and height).
- Decoded RGB pixel bytes.
- Pillow for image decoding and RGB conversion.
- Pandas DataFrames for duplicate grouping and filtering.

This approach identifies visually identical decoded pixel content even when filenames differ or images use different original color modes.

### Duplicate Detection Results

| Processing Stage | Result |
|---|---:|
| Original images | 7,023 |
| Duplicate groups within Training | 155 |
| Cross-split duplicate groups | 189 |
| Duplicate groups within Testing | 21 |
| Total redundant entries excluded | 426 |
| Unique images retained | 6,597 |

No cross-class duplicate-label conflicts were detected.

The final training, validation, and testing datasets were programmatically checked to confirm zero pixel-hash overlap between every pair of splits.

### Image Preprocessing

All images were:

1. Loaded and decoded using Pillow.
2. Converted into RGB format.
3. Resized to 224 × 224 pixels.
4. Normalized from the 0–255 range to the 0–1 range.
5. Encoded into four categorical classes.

**Input shape:** `(224, 224, 3)`

**Class index mapping:**

| Index | Class |
|---:|---|
| 0 | Glioma |
| 1 | Meningioma |
| 2 | No Tumor |
| 3 | Pituitary |

---

## Model Architectures

Two custom CNN architectures were implemented using TensorFlow and Keras.

### 1. Base CNN

The Base CNN consists of three convolutional blocks followed by a fully connected classification layer.

Architecture:

- Input layer: 224 × 224 × 3
- Conv2D: 32 filters, 3 × 3, ReLU
- MaxPooling2D
- Conv2D: 64 filters, 3 × 3, ReLU
- MaxPooling2D
- Conv2D: 128 filters, 3 × 3, ReLU
- MaxPooling2D
- Flatten
- Dense: 128 neurons, ReLU
- Dropout: 0.5
- Dense: 4 neurons, Softmax

**Total parameters:** 11,169,476

### 2. Tuned CNN

The Tuned CNN retains the three convolutional filter stages while introducing Batch Normalization and an expanded dense layer.

Architecture:

- Input layer: 224 × 224 × 3
- Conv2D: 32 filters, 3 × 3, ReLU
- Batch Normalization
- MaxPooling2D
- Conv2D: 64 filters, 3 × 3, ReLU
- Batch Normalization
- MaxPooling2D
- Conv2D: 128 filters, 3 × 3, ReLU
- Batch Normalization
- MaxPooling2D
- Flatten
- Dense: 256 neurons, ReLU
- Dropout: 0.5
- Dense: 4 neurons, Softmax

**Total parameters:** 22,246,596

### Training Configuration

| Parameter | Base CNN | Tuned CNN |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.0001 |
| Loss Function | Categorical Cross-Entropy | Categorical Cross-Entropy |
| Training Batch Size | 32 | 32 |
| Maximum Epochs | 15 | 20 |
| Early Stopping Patience | 5 | 5 |
| Model Checkpoint | Enabled | Enabled |
| Dropout | 0.5 | 0.5 |

Both models used EarlyStopping and ModelCheckpoint callbacks, monitoring validation loss and restoring the best-performing weights.

---

## Experimental Approach

### Initial Experiment: 70:30 Split

During the preliminary development stage, an initial experiment was conducted using a 70:30 training-to-validation split on an earlier, un-deduplicated dataset.

- Training images: 3,919
- Validation images: 1,681
- Separate test images: 1,600
- Training configuration: Fixed epoch training.
- EarlyStopping: Not used.
- ModelCheckpoint: Not used.
- Pixel-hash duplicate removal: Not performed.

The initial experiment produced the following test accuracies:

| Model | Test Accuracy |
|---|---:|
| Base CNN | 87.69% |
| Tuned CNN | 88.56% |

The results were not as satisfactory as expected. Validation loss increased during later training epochs, indicating overfitting. The absence of best-checkpoint restoration also meant that final evaluation used the weights from the last training epoch rather than the best validation-loss checkpoint.

The initial experiment therefore motivated further investigation into dataset quality, duplicate removal, training configuration, and checkpoint selection.

### Final Experiment: Leakage-Controlled 80:20 Split

The final experiment used the cleaned dataset after pixel-hash duplicate filtering.

- Training images: 4,404
- Validation images: 1,101
- Independent test images: 1,092
- Training configuration: Stratified 80:20 split.
- EarlyStopping: Enabled.
- ModelCheckpoint: Enabled.
- Pixel-hash duplicate removal: Applied.
- Best checkpoint restoration: Enabled.

The final experiment used validation metrics for model selection, followed by evaluation on the cleaned independent test set.

**Note:** The initial and final experiments differ in dataset curation, dataset composition, split ratio, and callback usage. Therefore, the observed performance improvement represents the combined effect of these changes and should not be attributed to the split ratio alone.

---

## Model Performance

### Validation and Test Results

| Metric | Base CNN | Tuned CNN |
|---|---:|---:|
| Validation Accuracy | 92.10% | 94.10% |
| Validation Loss | 0.2555 | 0.2247 |
| Test Accuracy | 93.32% | **95.51%** |
| Test Loss | 0.1898 | **0.1291** |
| Macro F1-score | 0.9258 | **0.9479** |
| Weighted F1-score | 0.9337 | **0.9546** |

### Tuned CNN: Per-Class Test Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.9621 | 0.9331 | 0.9474 | 299 |
| Meningioma | 0.8901 | 0.8586 | 0.8740 | 198 |
| No Tumor | 0.9772 | 1.0000 | 0.9885 | 300 |
| Pituitary | 0.9671 | 0.9966 | 0.9816 | 295 |
| Macro Average | 0.9491 | 0.9471 | 0.9479 | 1,092 |
| Weighted Average | 0.9545 | 0.9551 | 0.9546 | 1,092 |

### Key Observations

- Tuned CNN achieved 95.51% accuracy on the cleaned independent test set.
- Tuned CNN improved test accuracy by 2.19 percentage points over Base CNN.
- Glioma recall improved from 0.8562 in Base CNN to 0.9331 in Tuned CNN.
- No Tumor achieved 100% recall on the cleaned test set.
- Meningioma had the lowest recall at 85.86%, indicating scope for further improvement.

The Tuned CNN was selected for integration into the web application based on its validation and independent test performance.

---

## Web Application

The selected Tuned CNN was integrated into a local Flask web application.

### Frontend

The application provides:

- MRI image upload through file browsing or drag and drop.
- Image preview.
- Filename, dimensions, and file-size information.
- Replace and remove image controls.
- Analyze MRI functionality.
- Prediction result display.
- Four-class softmax model-score visualization.
- Responsive dashboard layout.
- Educational disclaimer.

### Backend

The Flask backend provides:

- Model loading once at application startup.
- Image upload validation.
- JPEG and PNG format verification.
- In-memory image preprocessing.
- 224 × 224 RGB resizing.
- Pixel normalization.
- Four-class model inference.
- Structured JSON responses.
- Error handling for invalid uploads and inference failures.

Uploaded images are processed in memory using `io.BytesIO` and are not permanently stored on disk.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Loads the web dashboard |
| POST | `/predict` | Accepts an MRI image and returns prediction results |

**Supported image formats:** JPG, JPEG, PNG

**Maximum upload size:** 10 MB

### Application Verification

The application was tested using:

- Flask HTTP endpoint tests.
- Synthetic JPG and PNG image uploads.
- Invalid and corrupted file validation.
- Oversized upload rejection.
- Model inference response validation.
- JavaScript mock-DOM and mock-fetch integration tests.

All 16 JavaScript integration tests passed.

These tests verify application functionality and the prediction pipeline, not clinical diagnostic accuracy.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Machine Learning Utilities | Scikit-learn |
| Visualization | Matplotlib |
| Backend | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Model Format | Keras `.keras` |
| Development Environment | VS Code, Python Virtual Environment |

---

## Project Structure

```text
Brain-Tumor-Detection/
│
├── brain_tumor_cnn.ipynb
│
├── base_cnn_best.keras
├── tuned_cnn_best.keras
│
├── brain_tumor_app/
│   ├── app.py
│   ├── requirements.txt
│   │
│   ├── models/
│   │   └── tuned_cnn_best.keras
│   │
│   ├── templates/
│   │   └── index.html
│   │
│   └── static/
│       ├── css/
│       │   └── style.css
│       │
│       └── js/
│           └── script.js
│
├── backups/
│
└── README.md
```

**Note:** The original dataset directories are maintained separately and are not reproduced in this structure. The original notebooks and backup files are preserved.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Brain-Tumor-Detection
```

### 2. Create a Virtual Environment

```bash
py -3.11 -m venv .venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install Flask==3.1.3
pip install tensorflow==2.22.0
pip install numpy==2.4.6
pip install Pillow==13.0.0
```

For notebook-based development, install the additional packages:

```bash
pip install pandas==3.1.2
pip install matplotlib==3.11.2
pip install scikit-learn==1.9.1
pip install jupyter ipykernel
```

**Dependency note:** The current application `requirements.txt` lists Flask, NumPy, and Pillow. TensorFlow must also be installed separately using the compatible project environment version shown above until the requirements file is updated.

### 5. Verify the Model File

Ensure that the following model file exists:

```text
brain_tumor_app/models/tuned_cnn_best.keras
```

The application loads this model when the Flask server starts.

---

## Running the Application

Navigate to the application directory:

```bash
cd brain_tumor_app
```

Start the Flask server:

```bash
python app.py
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

Upload a supported MRI image and select **Analyze MRI** to view the classification output.

Press `Ctrl + C` in the terminal to stop the server.

---

## Limitations

- The model was evaluated using a single public MRI dataset.
- External multi-institutional and clinical validation has not been performed.
- Patient-level grouping could not be established using verified patient identifiers.
- Meningioma recall remains comparatively lower than the other classes.
- Data augmentation was not incorporated into the reported baseline experiments.
- The Tuned CNN contains more than 22 million parameters.
- The web application is a local educational prototype using Flask's development server.
- Live browser-based visual testing has not been completed.
- Softmax scores represent model outputs and should not be interpreted as calibrated clinical probabilities.

---

## Future Improvements

- Apply MRI-appropriate image augmentation.
- Investigate class-weighted loss and focal loss to improve Meningioma recall.
- Explore Global Average Pooling to reduce model parameters.
- Evaluate transfer learning architectures such as EfficientNet and ResNet.
- Integrate Grad-CAM for visual model explainability.
- Perform external validation using independent multi-center datasets.
- Conduct more comprehensive usability and performance testing.
- Explore production-grade deployment and security improvements.

---

## Disclaimer

This project is developed strictly for educational and research purposes. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical interpretation.

Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## Acknowledgment

The author acknowledges Vellore Institute of Technology, Vellore, India, for providing the academic environment supporting this research project.
