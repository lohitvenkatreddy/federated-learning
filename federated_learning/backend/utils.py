# utils.py
# seeds, simple logging helpers

import random
import numpy as np
import torch
import yaml
import os
import pandas as pd

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def save_metrics_csv(history, run_id=None, out_dir="./experiments/logs"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(history)
    fname = f"metrics_{run_id}.csv" if run_id else "metrics_latest.csv"
    df.to_csv(os.path.join(out_dir, fname), index=False)
