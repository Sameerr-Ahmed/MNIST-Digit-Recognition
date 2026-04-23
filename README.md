# MNIST-Digit-Recognition
MNIST Digit Recognition using PyTorch. CNN trained on 70,000 handwritten digits. Achieved 98% accuracy. Includes GUI for real-time predictions on custom images.

## MNIST Digit Recognition
## Project Overview
This project recognizes handwritten digits (0-9) using a deep learning model built with PyTorch. It includes a graphical interface to test your own handwritten digit images.

## Model Performance
__ Training Accuracy: 99.18%
__ Validation Accuracy: 98.73%
__ Custom Handwriting Test: 10/10 Correct

## Installation Commands

Open terminal in the project folder and run these commands one by one:

pip install torch
pip install torchvision
pip install matplotlib
pip install numpy
pip install Pillow

Or install all together with this single command:

pip install torch torchvision matplotlib numpy Pillow

## How to Run This Project

### 1. Train the Model
python main.py

### 2. Run the GUI Application
python app.py

### 3. View Training Graphs
python visualization.py

## Files in This Project
__ main.py - Trains the model
__ app.py - GUI for testing custom images
__ model.py - Neural network structure
__ dataset.py - Loads training images
__ visualization.py - Shows accuracy and loss graphs
__ mnist_model.pth - Saved trained model
__ trainingSet/ - Folder with digit images for training

## How to Test Your Own Handwriting
1. Open Paint
2. Set to 28x28 pixels
3. Black background
4. White brush (thick)
5. Draw a digit (0-9)
6. Save as PNG in project folder
7. Run: python app.py
8. Select your image

## Troubleshooting Commands

If you get "No module named torch" error:
pip install torch torchvision

If you need to upgrade pip:
python -m pip install --upgrade pip

If you want to check Python version:
python --version

If you want to check PyTorch version:
python -c "import torch; print(torch.__version__)"

## Author
Sameer Ahmed 

## Date
April 2026
