# aggregator.py
# Implement FedAvg and simple robust aggregation methods (median, trimmed mean, clipping).

import copy
import torch
import numpy as np

def fedavg(updates):
    """Simple average of state_dicts. `updates` is list of state_dicts."""
    n = len(updates)
    avg = {}
    keys = updates[0].keys()
    for k in keys:
        stacked = torch.stack([u[k].float() for u in updates], dim=0)
        avg[k] = torch.mean(stacked, dim=0)
    return avg

def coordinate_median(updates):
    avg = {}
    keys = updates[0].keys()
    for k in keys:
        stacked = torch.stack([u[k].float() for u in updates], dim=0)
        avg[k] = torch.median(stacked, dim=0).values
    return avg

def trimmed_mean(updates, trim_ratio=0.2):
    avg = {}
    m = len(updates)
    trim_k = int(m * trim_ratio)
    keys = updates[0].keys()
    for k in keys:
        stacked = torch.stack([u[k].float() for u in updates], dim=0)  # shape (m, ...)
        # sort along 0
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed = sorted_vals[trim_k:m-trim_k] if trim_k > 0 else sorted_vals
        avg[k] = torch.mean(trimmed, dim=0)
    return avg

def l2_clip_and_avg(updates, clip_norm=2.0):
    clipped = []
    for u in updates:
        norm = torch.sqrt(sum(torch.sum(u[k].float()**2) for k in u.keys()))
        factor = min(1.0, clip_norm / (norm + 1e-12))
        cu = {k: (u[k].float() * factor) for k in u.keys()}
        clipped.append(cu)
    return fedavg(clipped)
