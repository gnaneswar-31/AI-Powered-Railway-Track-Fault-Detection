# AI-Powered Railway Track Fault Detection Using CNN

An image-classification project that uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify railway track images into two categories:

- **Defective** (class `0`)
- **Non defective** (class `1`)

> **Safety notice:** This is an academic prototype for experimentation. It must not be used as the sole basis for railway inspection, maintenance, or safety decisions.

## Project structure

```text
AI-Powered-Railway-Track-Fault-Detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Railway_Track_Fault_Detection_CNN.ipynb
├── models/
│   └── railway_track_fault_detection_cnn.keras
├── dataset/
│   ├── README.md
│   └── railway_dataset.zip
├── results/
│   └── (add evaluation plots here)
└── src/
    └── predict.py
```

## Dataset

The dataset archive is intended to be stored in `dataset/railway_dataset.zip`. It contains `train`, `valid`, and `test` folders, each with `Defective` and `Non defective` image classes.

Extract it so the resulting folder layout is:

```text
train/Defective/
train/Non defective/
valid/Defective/
valid/Non defective/
test/Defective/
test/Non defective/
```

The notebook originally uses Google Colab paths under `/content/`. Update the dataset path cells if running locally.

## Model workflow

1. Load and inspect railway track images using OpenCV.
2. Resize images to `120 × 120` pixels.
3. Scale pixel values to the `0–1` range.
4. Train a CNN using the training set and monitor it with the validation set.
5. Evaluate using the held-out test set and review the classification report and confusion matrix.
6. Predict whether a new railway track image is defective or non-defective.

The notebook trains for 15 epochs with batch size 16 using Adam and sparse categorical cross-entropy.

## Run the notebook

Install dependencies:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Railway_Track_Fault_Detection_CNN.ipynb
```

## Predict one image with the saved model

```bash
python src/predict.py path/to/railway_track_image.jpg
```

## Technologies

Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, Seaborn and scikit-learn.

## Model input and labels

- Input image size: `120 × 120 × 3`
- Output classes: `Defective`, `Non defective`
- Model file: `models/railway_track_fault_detection_cnn.keras`
