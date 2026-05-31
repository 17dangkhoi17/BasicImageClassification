# CIFAR-10 Image Classification using Custom CNN

This project focuses on designing and implementing a custom Convolutional Neural Network (CNN) architecture from scratch to classify images into 10 distinct categories using the CIFAR-10 dataset. Techniques such as data augmentation, dropout, and hyperparameter tuning are applied to optimize the model's performance.

---

## 🚀 Workflow & Usage Guide

### 1. Environment Setup
Make sure you have Python installed along with the required dependencies (such as `torch`, `torchvision`, `numpy`, and `matplotlib`). You can initialize the project by installing packages from your package manager or directly inside your active environment.

### 2. Dataset Preparation
The project is built around the raw CIFAR-10 python batches (`cifar-10-batches-py`). The pipeline utilizes dedicated loader utilities to structure the training, validation, and testing partitions.
```bash
python main/train.py --prepare_only
```

### 3. Model Training
Train the custom CNN model from scratch. The training loop utilizes modular helper functions to handle dataset batching, backpropagation, and state initialization. The execution automatically outputs the evaluation figures (loss.png, accuracy.png) upon completion. 
```bash
python main/train.py
```

### 4. Evaluation & Testing
To evaluate the final model's metrics on the dedicated test_batch and plot performance indicators (such as the confusion matrix), run either the test or evaluation script:
```bash
python main/test.py
```

### 5. Running the Demo Application
An interactive stream or local demo script is provided to let you visually test the trained weights against custom image data located within the sample folder.
```bash
python apps/demo.py
```

## 📊 Experimental Results
Exploratory data analysis, baseline testing, and interactive prototyping are documented within the training notebook. Diagnostic curves detailing continuous learning progress are saved directly under the results directory.

Architecture: Custom CNN Architecture built from scratch (models/model.py) & Pre-trained Baseline (models/pretrained_model.pth)

Highest Test Accuracy Achieved: Over 91%

Target Classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck
