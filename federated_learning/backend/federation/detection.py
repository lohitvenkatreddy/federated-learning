# detection.py
# Lightweight feature extraction and cosine-similarity-based outlier detection.

import torch
import numpy as np

def state_to_vector(state):
    """Flatten state_dict tensors into one 1D vector (CPU)."""
    parts = []
    for k in state:
        parts.append(state[k].float().view(-1))
    return torch.cat(parts)

def l2_norm(state):
    v = state_to_vector(state)
    return torch.norm(v).item()

def cosine_sim(a_state, b_state):
    a = state_to_vector(a_state)
    b = state_to_vector(b_state)
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    return cos

def detect_by_cosine(updates_dict):
    """
    updates_dict: {client_id: state_dict}
    returns flagged list and dict of cosines vs mean_update
    """
    # compute mean update
    cids = list(updates_dict.keys())
    vecs = {cid: state_to_vector(updates_dict[cid]) for cid in cids}
    stacked = torch.stack([vecs[cid] for cid in cids], dim=0)
    mean_vec = torch.mean(stacked, dim=0)
    cosines = {cid: float(torch.nn.functional.cosine_similarity(vecs[cid].unsqueeze(0), mean_vec.unsqueeze(0)).item()) for cid in cids}
    vals = np.array(list(cosines.values()))
    mean = np.mean(vals)
    std = np.std(vals)
    # flag those more than 1.5 std below mean
    threshold = mean - 1.5 * std
    flagged = [cid for cid, v in cosines.items() if v < threshold]
    return flagged, cosines
