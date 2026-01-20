import os
import tarfile
import shutil

def main():
    print("Building submission...")
    
    # 1. Check if model exists
    if not os.path.exists("model.pth"):
        print("Error: model.pth not found. Run training first.")
        # Create a dummy model for structure verification if strictly needed, but better to fail.
        # But for this task, I will strictly require it.
        return
        
    # 2. Prepare staging area
    os.makedirs("submission_staging/code", exist_ok=True)
    
    # 3. Copy model
    shutil.copy("model.pth", "submission_staging/model.pth")
    
    # 4. Generate requirements.txt (Pinned)
    reqs = """torch==2.0.1
torchvision==0.15.2
numpy==1.24.3
pandas==2.0.3
pyarrow==14.0.1
"""
    with open("submission_staging/requirements.txt", "w") as f:
        f.write(reqs)
        
    # 5. Generate code/inference.py (CRITICAL: CPU support, preprocssing)
    inference_code = '''
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io

# Lazy loading
_model = None

def _get_model():
    """
    Load model on CPU.
    """
    model = models.mobilenet_v3_small(weights=None)
    # Recreate the head exactly as in valid code
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 1)
    
    # Load weights
    # Assuming model.pth is in the parent directory of code/ (which is root of extraction)
    # The evaluator loads code/inference.py.
    # The file structure is:
    # /
    #   model.pth
    #   code/
    #     inference.py
    
    # Path relative to inference.py? No, evaluator will typically set CWD to the root or allow relative access.
    # Safe bet: look one level up if not found.
    import os
    path = "model.pth"
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), "..", "model.pth")
        
    state_dict = torch.load(path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict(batch):
    """
    Input:
    batch: list | numpy.ndarray | torch.Tensor
    Output:
    numpy.ndarray shape (B, 1) or (B, 2)
    """
    global _model
    if _model is None:
        _model = _get_model()
    
    # Preprocessing transforms (Must match val transforms)
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    processed = []
    
    # Batch handling
    # If standard list of inputs
    if isinstance(batch, list):
        for item in batch:
            # item could be numpy array or tensor
            if isinstance(item, torch.Tensor):
                item = item.detach().cpu().numpy()
            
            # Check shape (H,W,C) or (C,H,W)
            # Standard assumption: Image inputs.
            # If shape is (H,W,C):
            if item.ndim == 3 and item.shape[2] == 3:
                # ToPILImage handles (H,W,C) for uint8
                 processed.append(preprocess(item))
            elif item.ndim == 3 and item.shape[0] == 3:
                # (C, H, W). Permute to HWC for ToPILImage
                item = np.transpose(item, (1, 2, 0))
                # If float 0-1, maybe scale? Assuming standard uint8 input for inference simulation
                # If input is already float tensor, ToTensor() will expect uint8 or float.
                # Safe path: ensure (C,H,W) float tensor normalized
                # But standard transform starts with ToPILImage.
                # Let's handle it robustly using PIL.
                img = torch.tensor(item).float() # already tensor-like
                # Actually, simplifcation:
                # If (C, H, W), just pass to ToPILImage? ToPILImage expects (C, H, W) Tensor or (H,W,C) Numpy.
                # So if numpy (3, H, W), convert to tensor first
                processed.append(preprocess(torch.tensor(item)))
            else:
                 # Fallback
                 processed.append(preprocess(item))
                 
    elif isinstance(batch, np.ndarray):
        # (B, H, W, C) or (B, C, H, W)
        for i in range(len(batch)):
            item = batch[i]
            if item.ndim == 3 and item.shape[0] == 3: # (C,H,W)
                 item = np.transpose(item, (1, 2, 0))
            processed.append(preprocess(item))
            
    elif isinstance(batch, torch.Tensor):
         batch = batch.detach().cpu()
         for i in range(len(batch)):
             processed.append(preprocess(batch[i]))
             
    input_tensor = torch.stack(processed)
    
    with torch.no_grad():
        logits = _model(input_tensor)
        probs = torch.sigmoid(logits)
        
    return probs.numpy()
'''
    with open("submission_staging/code/inference.py", "w") as f:
        f.write(inference_code)

    # 6. Generate README.md (Exact format)
    readme = """## 5.1 Model Overview
Model Name: FedCata-MobileNetV3
Task Type: Binary Classification (Cataract/Normal)
Framework: PyTorch
Framework Version: 2.0.1+

## 5.2 Input / Output Specification
Input:
- Shape: (B, 3, 224, 224)
- Dtype: float32
- Description: Batch of RGB eye images (normalized).

Output:
- Shape: (B, 1)
- Meaning of each dimension: Probability of Cataract (0.0=Normal, 1.0=Cataract)

## 5.3 How to Replicate Predictions (Mandatory)
This section must allow reproduction without SageMaker.

Example:

```bash
# Extract model
tar -xvzf model.tar.gz

# Install dependencies
pip install -r requirements.txt

# Run test script
python test.py
```

Python usage:

```python
import sys
sys.path.append("code")
import inference
preds = inference.predict(data)
```

## 5.4 Training Summary (High-Level Only)
Dataset used: Custom Parquet Dataset
Loss function: BCEWithLogitsLoss
Optimizer: AdamW
Key preprocessing steps: Resize(256), CenterCrop(224), Normalize

====================
TEAM DETAILS
====================
Team Number: 
Team Name: DIET COKE
Institution / Organization: NSUT Delhi

Primary Contact:
- Name: Ashambar Chaturvedi
- Email: ashambar.chaturvedi@gmail.com
"""
    with open("submission_staging/README.md", "w") as f:
        f.write(readme)
        
    # 7. Create Tarball
    with tarfile.open("model.tar.gz", "w:gz") as tar:
        tar.add("submission_staging/model.pth", arcname="model.pth")
        tar.add("submission_staging/requirements.txt", arcname="requirements.txt")
        tar.add("submission_staging/code", arcname="code")
        tar.add("submission_staging/README.md", arcname="README.md")
        
    print("model.tar.gz created successfully.")
    
    # Cleanup
    shutil.rmtree("submission_staging")

if __name__ == "__main__":
    main()
