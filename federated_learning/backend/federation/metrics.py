# metrics.py
# Evaluation helper(s)

import torch
from sklearn.metrics import accuracy_score
import numpy as np

def evaluate_accuracy(model, test_loader, device="cpu"):
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb)
            p = torch.argmax(out, dim=1).cpu().numpy()
            preds.append(p)
            targets.append(yb.numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    return float(accuracy_score(targets, preds))
