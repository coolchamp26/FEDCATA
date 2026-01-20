import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def compute_metrics(y_true, y_pred, threshold=0.5):
    """
    Computes binary classification metrics.
    y_true: tensor or numpy array of true labels
    y_pred: tensor or numpy array of probabilities (not logits)
    """
    if not isinstance(y_true, np.ndarray):
        y_true = y_true.detach().cpu().numpy()
    if not isinstance(y_pred, np.ndarray):
        y_pred = y_pred.detach().cpu().numpy()
        
    # Binarize
    y_pred_bin = (y_pred > threshold).astype(int)
    y_true = y_true.astype(int)
    
    acc = accuracy_score(y_true, y_pred_bin)
    prec = precision_score(y_true, y_pred_bin, zero_division=0)
    rec = recall_score(y_true, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true, y_pred_bin, zero_division=0)
    
    try:
        cm = confusion_matrix(y_true, y_pred_bin)
    except:
        cm = np.zeros((2,2))
        
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm
    }
