import torch
import torch.nn as nn

# Encoder to extract features from the image
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(128 * 8 * 8, 256)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = torch.relu(self.fc(x))
        return x


# The diffusion process model to predict the action
class DiffusionProcess(nn.Module):
    def __init__(self, input_size, action_size):
        super(DiffusionProcess, self).__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, action_size)  # Predict [linear_velocity, angular_velocity]

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# Main model that uses the encoder and diffusion process
class DiffusionModelWithGoal(nn.Module):
    def __init__(self, num_steps=5, beta_start=0.1, beta_end=0.5):  # Multi-step diffusion parameters
        super(DiffusionModelWithGoal, self).__init__()
        self.encoder = Encoder()
        self.diffusion_process = DiffusionProcess(512, 2)  # 512 = 256(current) + 256(goal)
        self.num_steps = num_steps

        # Solution: Sinusoidal noise schedule
        self.betas = 0.1 + 0.4 * torch.sin(torch.linspace(0, torch.pi, num_steps))

    def forward(self, current_img, goal_img):
        # Encode current and goal images
        current_encoding = self.encoder(current_img)
        goal_encoding = self.encoder(goal_img)

        # Multi-step noise addition (forward diffusion process)
        noisy_current_encoding = current_encoding.clone()

        # Add noise using the sinusoidal schedule
        for t in range(self.num_steps):
            noise = torch.randn_like(noisy_current_encoding) * self.betas[t]
            noisy_current_encoding = noisy_current_encoding + noise

        # Concatenate noisy current encoding with the goal encoding
        combined_encoding = torch.cat((noisy_current_encoding, goal_encoding), dim=1)

        # Predict action through diffusion process
        action = self.diffusion_process(combined_encoding)
        return action