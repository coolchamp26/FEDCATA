import torch
import torch.nn as nn
from torchvision import models

def get_model(device='cpu'):
    # MobileNetV3 Small (efficient)
    model = models.mobilenet_v3_small(weights='DEFAULT')
    
    # Replace classifier
    # Default classifier[3] is the final Linear layer
    num_ftrs = model.classifier[3].in_features
    
    # Binary classification head
    model.classifier[3] = nn.Linear(num_ftrs, 1)
    
    model = model.to(device)
    return model
