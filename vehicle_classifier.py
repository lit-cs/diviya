import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# CONFIG
DATA_DIR = './data/vehicles'  # Folder structure: data/vehicles/car/, data/vehicles/truck/, etc.
BATCH_SIZE = 32
NUM_CLASSES = 4  # Adjust based on your dataset (e.g., car, truck, bus, motorcycle)
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

# Data transforms (resize and normalize for ImageNet pretrained models)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Datasets and loaders
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Use a pretrained model (transfer learning)
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)  # Adjust final layer to output correct number of classes

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training loop
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0
    correct, total = 0, 0
    for images, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {running_loss/total:.4f}, Accuracy: {correct/total:.4f}")

print("Training complete.")
torch.save(model.state_dict(), 'vehicle_classifier.pth')