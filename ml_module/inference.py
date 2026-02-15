import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(project_root, "dataset")
model_path = os.path.join(project_root, "model.pth")

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load validation dataset
val_dataset = datasets.ImageFolder(os.path.join(dataset_path, "val"), transform=transform)
val_loader = DataLoader(val_dataset, batch_size=16)

class_names = val_dataset.classes
num_classes = len(class_names)

print("Classes:", class_names)

# Load model
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights=None)  # No pretrained loading here
model.fc = nn.Linear(model.fc.in_features, num_classes)

model.load_state_dict(torch.load(model_path))
model = model.to(device)
model.eval()

all_preds = []
all_labels = []

# Run validation
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Convert to numpy arrays
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# Accuracy
accuracy = accuracy_score(all_labels, all_preds)
print(f"\nOverall Accuracy: {accuracy * 100:.2f}%")

# Detailed metrics
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Confusion Matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(all_labels, all_preds))
