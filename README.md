# Traffic Sign Recognition

A deep learning project for classifying German traffic signs using CNN and ResNet models on the GTSRB dataset.

## Overview

This project builds a traffic sign recognition pipeline with PyTorch. It includes dataset loading, model training, validation, final test evaluation, hyperparameter experiments, and a Gradio web interface for image upload or webcam-based prediction.

## Features

- Simple CNN model for baseline classification
- ResNet-style model optimized for 32x32 traffic sign images
- GTSRB train, validation, and test evaluation pipeline
- Early stopping and learning-rate scheduling
- Hyperparameter search for learning rate, batch size, and dropout
- Gradio demo with OpenCV-based traffic sign region detection

## Technologies

- Python
- PyTorch
- Torchvision
- Pandas
- Matplotlib
- OpenCV
- Gradio

## Project Structure

```text
.
+-- config.py
+-- dataset.py
+-- evaluate.py
+-- main.py
+-- model.py
+-- model_ResNet.py
+-- train2.py
+-- hyperparam_search2.0.py
+-- web3.0.py
+-- requirements.txt
+-- README.md
```

## Dataset

This project uses the GTSRB traffic sign dataset.

Expected local dataset structure:

```text
data/GTSRB/
+-- Train/
|   +-- 0/
|   +-- 1/
|   +-- ...
+-- Test.csv
```

Large datasets and trained model weights are not included in this repository. Put your dataset under `data/GTSRB`, or set the dataset path with the `GTSRB_DATA_DIR` environment variable.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Train or evaluate the ResNet model:

```bash
python main.py
```

If trained weights already exist, the script loads them and evaluates the test set. If no weights are found, it trains a new model first.

Run hyperparameter experiments:

```bash
python hyperparam_search2.0.py
```

Run the Gradio web demo:

```bash
python web3.0.py
```

## Results

The repository includes saved visualizations from model training and hyperparameter experiments:

- `(ResNet2)loss_curve.png`
- `(simple_CNN2)loss_curve.png`
- `exp1_lr_bs.png`
- `exp2_dropout.png`

## Notes

The original trained `.pth` files are excluded from GitHub because model weights can be large. If you want to share trained weights, upload them separately through GitHub Releases or another storage service and link them here.
