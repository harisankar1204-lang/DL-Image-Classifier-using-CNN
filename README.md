# DL-Convolutional Deep Neural Network for Image Classification

## AIM
To develop a convolutional neural network (CNN) classification model for the given dataset.

## THEORY
The MNIST dataset consists of 70,000 grayscale images of handwritten digits (0-9), each of size 28×28 pixels. The task is to classify these images into their respective digit categories. CNNs are particularly well-suited for image classification tasks as they can automatically learn spatial hierarchies of features through convolutional layers, pooling layers, and fully connected layers.

## Neural Network Model
Include the neural network model diagram.

## DESIGN STEPS
STEP 1:
Import necessary libraries for PyTorch, torchvision, visualization, and evaluation metrics.

STEP 2:
Define image transformations: convert tensors and normalize dataset between -1 and 1.

STEP 3:
Load MNIST training and testing datasets with transformations and enable downloading automatically.

STEP 4:
Create DataLoader objects for training and testing datasets with batch processing.

STEP 5:
Define CNNClassifier class with convolution, pooling, and fully connected layers.

STEP 6:
Implement forward function using ReLU activations, pooling, and flattening before classification.

STEP 7:
Initialize CNN model, move to GPU if available, and display summary.

STEP 8:
Define cross-entropy loss function and Adam optimizer with learning rate 0.001.

STEP 9:
Train model for epochs: forward pass, compute loss, backpropagate, and update parameters.

STEP 10:
Test model: predict outputs, calculate accuracy, store predictions, and generate confusion matrix.

STEP 11:
Visualize confusion matrix using heatmap and display classification report with precision metrics.

STEP 12:
Predict single image: load from dataset, infer, and display actual-predicted labels.
## PROGRAM

### Name:S.HARISH

### Register Number:212225243001

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root="./data", train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root="./data", train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

class CNNClassifier(nn.Module):
    def __init__(self):
        super(CNNClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1)  # 16 filters, 3x3
        self.conv2 = nn.Conv2d(16, 32, 3, 1) # 32 filters, 3x3
        self.fc1 = nn.Linear(32*5*5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 32*5*5)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_model(model, train_loader, num_epochs=5):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

train_model(model, train_loader, num_epochs=5)

def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(f"Test Accuracy: {correct/total:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=[str(i) for i in range(10)]))

test_model(model, test_loader)

def predict_image(model, image_index, dataset):
    model.eval()
    image, label = dataset[image_index]
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    plt.imshow(image.cpu().squeeze(), cmap="gray")
    plt.title(f'Actual: {label} | Predicted: {predicted.item()}')
    plt.axis("off")
    plt.show()

predict_image(model, image_index=80, dataset=test_dataset)


### OUTPUT

## Training Loss per Epoch

Include the Training Loss per epoch
<img width="252" height="127" alt="image" src="https://github.com/user-attachments/assets/18a86ddd-26de-4677-a9db-ce539f8850b4" />


## Confusion Matrix

Include confusion matrix here
<img width="825" height="643" alt="image" src="https://github.com/user-attachments/assets/60f5adcf-69c9-4fa5-997b-b7c603eb4a75" />


## Classification Report
Include classification report here
<img width="570" height="380" alt="image" src="https://github.com/user-attachments/assets/6f1cb947-09bb-437c-828a-6ee28e1d9039" />


### New Sample Data Prediction
Include your sample input and output here
<img width="478" height="506" alt="image" src="https://github.com/user-attachments/assets/6694fe35-0fa3-492f-878f-b4962efd6d3d" />


## RESULT
A convolutional neural network (CNN) classification model for the given dataset was developed and executed successfully.
