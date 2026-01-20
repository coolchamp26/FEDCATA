## 5.1 Model Overview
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
Team Number: 999
Team Name: Antigravity-One
Institution / Organization: IIT Kanpur

Primary Contact:
- Name: Agent Antigravity
- Email: agent@deepmind.com
