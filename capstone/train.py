import os
import sys
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
import numpy as np
from PIL import Image


current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)

from nav_model import ViTNavigationModel
from data_preparation import load_csv, convert_images, prepare_data

# Custom Dataset for Navigation
class NavigationDataset(Dataset):
    def __init__(self, images, velocities, transform=None):
        self.images = images
        self.velocities = velocities
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load image and apply transformations
        image = self.images[idx]
        image = Image.fromarray(image)  # Convert to PIL Image
        if self.transform:
            image = self.transform(image)

        # Load velocities
        velocity = torch.tensor(self.velocities[idx], dtype=torch.float32)

        return image, velocity

# Transformations for images
transform = Compose([
    Resize((224, 224)),                       # Resize to 224x224
    ToTensor(),                               # Convert PIL image to tensor
    Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
])

# Prepare DataLoader
def create_dataloader(images, velocities, batch_size=16, shuffle=True):
    dataset = NavigationDataset(images, velocities, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader

# Main Training Script
if __name__ == "__main__":
    csv_path = "/home/user/ros2_ws/src/capstone/data/bag_data.csv"  # Path to your dataset CSV
    height, width = 200, 200
    batch_size = 16
    learning_rate = 1e-4
    epochs = 20

    # Load and preprocess the dataset
    df_vel_cam = load_csv(csv_path)
    df_vel_cam = convert_images(df_vel_cam, height, width)
    (X_train, y_train), (X_val, y_val) = prepare_data(df_vel_cam, height, width)

    # Create DataLoaders
    train_loader = create_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, batch_size=batch_size, shuffle=False)

    # Initialize model, loss function, and optimizer
    model = ViTNavigationModel().to("cuda" if torch.cuda.is_available() else "cpu")
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, velocities in train_loader:
            # images, velocities = images.to("cuda"), velocities.to("cuda")

            # Forward pass
            predictions = model(images)
            loss = criterion(predictions, velocities)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss / len(train_loader)}")

    # Save the trained model
    torch.save(model.state_dict(), "/home/user/ros2_ws/src/capstone/models/visual_navigation_model.pth")
    print("Model saved as vit_navigation_model.pth at /home/user/ros2_ws/src/capstone/models/")