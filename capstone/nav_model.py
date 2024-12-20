import torch
import torch.nn as nn
from torchvision.models import vit_b_16  # Vision Transformer base model

class ViTNavigationModel(nn.Module):
    def __init__(self):
        super(ViTNavigationModel, self).__init__()
        # Load pretrained Vision Transformer
        self.vit = vit_b_16(pretrained=True)

        # Access the input features of the last layer
        in_features = self.vit.heads[0].in_features  # Get in_features from the first layer in the Sequential block

        # Replace the classification head with a regression head
        self.vit.heads = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 2)  # Output: [Linear Velocity, Angular Velocity]
        )
        
    def forward(self, x):
        return self.vit(x)  # Forward pass through the modified ViT model
