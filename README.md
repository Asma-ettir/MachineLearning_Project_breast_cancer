# Breast Cancer Detection Chatbot

A machine learning-based chatbot application that extracts features from medical images and predicts breast cancer diagnosis using XGBoost and ANN models.

## 🎯 Project Overview

This project implements:
1. **Feature Extraction**: Extracts 30 morphological features from medical images (similar to Wisconsin Diagnostic Dataset)
2. **Model Training**: Trains XGBoost and ANN models on breast cancer data
3. **Chatbot Interface**: Streamlit-based web application for image upload and prediction

## 📋 Features

- **Feature Extraction from Scratch**: Extracts 30 features from medical images including:
  - Radius, Texture, Perimeter, Area
  - Smoothness, Compactness, Concavity
  - Concave Points, Symmetry, Fractal Dimension
  - Mean, Standard Error, and Worst values for each feature

- **Two Model Options**:
  - **XGBoost**: Gradient boosting model (recommended, ~98% accuracy)
  - **ANN**: Artificial Neural Network with dropout layers

- **User-Friendly Interface**: 
  - Upload medical images
  - View extracted features
  - Get predictions with confidence scores
  - See feature importance

## 🚀 Installation

1. **Clone or download this repository**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## 📝 Usage

### Step 1: Train the Models

First, train and save the models:

```bash
python train_models.py
```

This will:
- Load and preprocess the data from `data.csv`
- Train XGBoost and ANN models
- Save models to the `models/` directory

### Step 2: Run the Chatbot

Start the Streamlit application:

```bash
streamlit run chatbot_app.py
```

The application will open in your browser at `http://localhost:8501`

### Step 3: Use the Chatbot

1. **Upload an Image**: Click "Choose an image file" and select a medical image
2. **Extract Features**: Click "Extract Features & Predict" button
3. **View Results**: 
   - See the diagnosis (Benign/Malignant)
   - Check prediction probabilities
   - View extracted features
   - See feature importance (for XGBoost)

## 📁 Project Structure

```
G_projetML/
├── data.csv                          # Breast cancer dataset
├── breast_cancer_models (1).ipynb   # Original notebook with models
├── feature_extractor.py              # Feature extraction module
├── train_models.py                   # Model training script
├── chatbot_app.py                    # Streamlit chatbot application
├── dicom_converter.py                # DICOM to PNG converter (for MRI images)
├── quick_start.py                    # Quick test script
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── IMAGE_SOURCES.md                  # Guide: Where to get medical images
└── models/                           # Saved models (created after training)
    ├── xgboost_model.json
    ├── ann_model.h5
    ├── scaler.pkl
    └── feature_names.json
```

## 🔧 Technical Details

### Feature Extraction

The `BreastCancerFeatureExtractor` class:
- Preprocesses medical images (grayscale conversion, resizing)
- Segments cell nuclei using Otsu thresholding
- Extracts morphological features from contours
- Calculates mean, standard error, and worst values

### Models

- **XGBoost**: 
  - 500 estimators
  - Max depth: 4
  - Learning rate: 0.02
  - Accuracy: ~98%

- **ANN**:
  - Architecture: 128 → 64 → 32 → 1
  - Dropout layers for regularization
  - Binary classification with sigmoid output

## ⚠️ Important Notes

1. **Medical Disclaimer**: This tool is for educational and research purposes only. Always consult qualified medical professionals for actual diagnosis and treatment.

2. **Image Requirements**: 
   - Supported formats: PNG, JPG, JPEG, TIF, TIFF
   - Works best with histopathology or mammography images
   - For MRI (IRM) images: Use `dicom_converter.py` to convert DICOM to PNG first
   - Images are automatically preprocessed
   - **See `IMAGE_SOURCES.md` for where to get medical images**

3. **Model Training**: Make sure to run `train_models.py` before using the chatbot.

## 🐛 Troubleshooting

- **Models not found**: Run `train_models.py` first
- **Import errors**: Install all dependencies from `requirements.txt`
- **Feature extraction fails**: Ensure the image is a valid medical image format

## 📊 Dataset

The project uses the Wisconsin Breast Cancer Diagnostic Dataset with:
- 569 samples
- 30 features
- Binary classification: Malignant (M) vs Benign (B)

## 👨‍💻 Author

Machine Learning Project - Breast Cancer Detection

## 📄 License

This project is for educational purposes.

