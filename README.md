# FedCata-DP: Federated Privacy-Preserving Cataract Screening

FedCata-DP is a lightweight cataract screening model designed for **federated validation** (not federated training).  
The submission follows a strict plug-and-play inference contract so evaluators can generate predictions automatically without manual steps.

---

## 5.1 Model Overview

Model Name: FedCata-DP (MobileNetV3-Small Binary Classifier)  
Task Type: Classification (Binary)  
Framework: PyTorch  
Framework Version: torch==2.0.1, torchvision==0.15.2  

---

## 5.2 Input / Output Specification

Input:
- Shape: (B, H, W, C) or (B, C, H, W)
- Dtype: list | numpy.ndarray | torch.Tensor
- Description: Batch of RGB eye images. The inference wrapper internally resizes to **224×224** and applies ImageNet normalization.

Output:
- Shape: (B, 1)
- Meaning of each dimension:
  - column 0: probability of **Cataract** (range 0–1)

---

## 5.3 How to Replicate Predictions (Mandatory)

### Extract submission
```bash
tar -xvzf model.tar.gz

pip install -r requirements.txt

```

### Python usage
```python
python test_submission.py

import sys
sys.path.append("code")

import inference

# batch can be list / numpy array / torch tensor
preds = inference.predict(batch)
print(preds.shape)   # (B, 1)
print(preds[:3])
```

---

## 5.4 Training Summary (High-Level Only)

Dataset used: Cataract Screening Dataset (Parquet-based mobile eye images)  
Loss function: BCEWithLogitsLoss (Binary classification)  
Optimizer: AdamW  

Key preprocessing steps:
- Resize to 224×224
- ImageNet normalization
- Robust augmentations to simulate real-world + DP perturbations:
  - Blur, JPEG compression artifacts
  - Brightness/contrast jitter
  - Gaussian noise
  - Random occlusion (cutout)

---

====================
TEAM DETAILS
====================
Team Number: e39066
Team Name: DIET COKE  
Institution / Organization: NSUT Delhi, NIIT

Primary Contact:
- Name: Ashambar Chaturvedi  
- Email: ashambar.chaturvedi@gmail.com
