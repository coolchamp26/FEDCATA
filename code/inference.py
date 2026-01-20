import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import os
from PIL import Image

# Global model variable for lazy loading
_model = None
_device = 'cpu'

def _get_model_arch():
    """
    Recreates the exact model architecture used in training.
    """
    # MobileNetV3 Small (efficient)
    model = models.mobilenet_v3_small(weights=None) # No weights needed, we load state_dict
    
    # Replace classifier
    # Default classifier[3] is the final Linear layer
    num_ftrs = model.classifier[3].in_features
    
    # Binary classification head
    model.classifier[3] = nn.Linear(num_ftrs, 1)
    
    return model

def _preprocess_batch(batch):
    """
    Standardize the input batch to (B, 3, 224, 224) torch.Tensor
    and apply normalization.
    """
    # Define normalization parameters (ImageNet defaults)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(_device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(_device)

    # 1. Convert to Tensor if needed
    if isinstance(batch, list):
        # customized handling if it's a list of numpy arrays or something
        # assuming list of (H, W, C) numpy arrays or similar
        batch = np.stack(batch)
    
    if isinstance(batch, np.ndarray):
        # Assuming (B, H, W, C) or (B, C, H, W)
        # We need (B, C, H, W)
        tensor = torch.from_numpy(batch).float()
        
        # Heuristic to detect channel last (B, H, W, 3) -> permute to (B, 3, H, W)
        if tensor.ndim == 4 and tensor.shape[-1] == 3:
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.ndim == 3 and tensor.shape[-1] == 3: # (H, W, 3) single image
             tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    elif isinstance(batch, torch.Tensor):
        tensor = batch.float()
    else:
        raise ValueError(f"Unsupported batch type: {type(batch)}")

    # 2. Resize if necessary to 224x224
    # We use torch.nn.functional.interpolate for simplicity
    if tensor.shape[-2:] != (224, 224):
        tensor = torch.nn.functional.interpolate(tensor, size=(224, 224), mode='bilinear', align_corners=False)

    # 3. Scale to [0, 1] if in [0, 255]
    if tensor.max() > 1.0:
        tensor = tensor / 255.0

    # 4. Normalize
    tensor = tensor.to(_device)
    tensor = (tensor - mean) / std

    return tensor

def _load_model():
    global _model
    if _model is None:
        # Locate model.pth relative to this file
        # code/inference.py -> .. -> model.pth
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "model.pth")
        
        if not os.path.exists(model_path):
            # Fallback for different CWD scenarios or flat structures
             if os.path.exists("model.pth"):
                 model_path = "model.pth"
        
        print(f"Loading model from {model_path}...")
        
        model = _get_model_arch()
        state_dict = torch.load(model_path, map_location=_device)
        model.load_state_dict(state_dict)
        model.to(_device)
        model.eval()
        _model = model

def predict(batch):
    """
    Input:
        batch: list | numpy.ndarray | torch.Tensor
    Output:
        numpy.ndarray of shape (B, 1)
    """
    _load_model()
    
    # Preprocess
    input_tensor = _preprocess_batch(batch)
    
    # Inference
    with torch.no_grad():
        output = _model(input_tensor)
        # Output is logits. Apply sigmoid to get probabilities? 
        # Guideline says "Output: (B, 1), column 0: probability of Cataract (range 0–1)"
        probs = torch.sigmoid(output)
        
    return probs.cpu().numpy()
