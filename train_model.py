import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os

# 1. Setup Folders
DATASET_PATH = "dataset"
MODEL_SAVE_PATH = "models/food_model.pth"
os.makedirs("models", exist_ok=True)

# 2. Data Transforms (Matches the 224x224 input)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load Dataset dynamically from your folders
full_dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
class_names = full_dataset.classes
num_classes = len(class_names)
print(f"✅ Found {num_classes} classes: {class_names}")

# 4. Split Data (80% Train, 20% Val)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# 5. Build Model (ResNet18)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights='IMAGENET1K_V1') # Pre-trained on millions of images
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, num_classes) # Adjust for your 15 classes
model = model.to(device)

# 6. Training Parameters
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001) # Lower LR for transfer learning

# 7. Train Loop
num_epochs = 15
print("🚀 Starting training...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(train_loader):.4f}")

# 8. Save Model Weights
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"🎉 Model saved to {MODEL_SAVE_PATH}")