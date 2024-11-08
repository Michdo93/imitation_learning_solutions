import torch
from torch import nn
from torchvision.models import resnet50
import math

# Define sinusoidal positional encoding function
def get_sinusoidal_encoding(n_position, d_model):
    """Generates sinusoidal positional encoding for each position in a sequence."""
    pos_encoding = torch.zeros(n_position, d_model)
    position = torch.arange(0, n_position, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
    
    pos_encoding[:, 0::2] = torch.sin(position * div_term)
    pos_encoding[:, 1::2] = torch.cos(position * div_term)
    
    return pos_encoding

# Define custom DETR model
class DETR(nn.Module):
    def __init__(self, num_classes, hidden_dim=256, nheads=8, num_encoder_layers=6, num_decoder_layers=6):
        super().__init__()
        # ResNet-50 backbone
        self.backbone = resnet50()
        del self.backbone.fc
        self.conv = nn.Conv2d(2048, hidden_dim, 1)
        self.transformer = nn.Transformer(hidden_dim, nheads, num_encoder_layers, num_decoder_layers)
        self.linear_class = nn.Linear(hidden_dim, num_classes + 1)
        self.linear_bbox = nn.Linear(hidden_dim, 4)
        self.query_pos = nn.Parameter(torch.rand(100, hidden_dim))  # Object queries

        # Generate sinusoidal positional encodings
        self.row_embed = get_sinusoidal_encoding(50, hidden_dim // 2)
        self.col_embed = get_sinusoidal_encoding(50, hidden_dim // 2)

        # Initialize learnable parameters for sinusoidal encoding adjustment
        self.row_embed_learnable = nn.Parameter(torch.zeros_like(self.row_embed))
        self.col_embed_learnable = nn.Parameter(torch.zeros_like(self.col_embed))

        print("Initialized DETR model with combined sinusoidal and learnable positional encoding.")

    def forward(self, inputs):
        x = self.backbone.conv1(inputs)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        h = self.conv(x)
        
        H, W = h.shape[-2:]
        
        # Combine sinusoidal and learnable encodings
        pos = torch.cat([
            (self.col_embed + self.col_embed_learnable)[:W].unsqueeze(0).repeat(H, 1, 1),
            (self.row_embed + self.row_embed_learnable)[:H].unsqueeze(1).repeat(1, W, 1),
        ], dim=-1).flatten(0, 1).unsqueeze(1).to(h.device)
        
        h = self.transformer(pos + 0.1 * h.flatten(2).permute(2, 0, 1), self.query_pos.unsqueeze(1)).transpose(0, 1)
        
        return {'pred_logits': self.linear_class(h), 'pred_boxes': self.linear_bbox(h).sigmoid()}

def load_model(weights_path, num_classes=91):
    model = DETR(num_classes)
    state_dict = torch.load(weights_path, map_location='cpu')
    
    # Load the state dict with strict=False to ignore unexpected keys
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    print("Model loaded and set to eval mode.")
    return model