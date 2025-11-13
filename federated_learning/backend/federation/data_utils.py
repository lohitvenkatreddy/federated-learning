# data_utils.py
# Load CIFAR-10, create IID and Dirichlet (Non-IID) splits, return DataLoaders.

import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader
import numpy as np

def load_cifar10(root="./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
    ])
    train = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    test  = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
    return train, test

def iid_split_indices(num_clients, num_samples, seed=42):
    """
    Simple IID split: return list of index arrays, each of size num_samples.
    num_samples: samples per client (ensure num_clients*num_samples <= len(train))
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(num_clients * num_samples)
    rng.shuffle(idx)
    return [idx[i*num_samples:(i+1)*num_samples] for i in range(num_clients)]

def dirichlet_split(train_targets, num_clients=10, alpha=0.5, min_size=10, seed=42):
    """
    Dirichlet partitioning (Non-IID) over classes. Returns list of indices per client.
    """
    rng = np.random.default_rng(seed)
    num_classes = np.max(train_targets) + 1
    class_indices = [np.where(train_targets == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        inds = class_indices[c]
        if len(inds) == 0:
            continue
        proportions = rng.dirichlet(alpha=[alpha]*num_clients)
        # enforce minimum
        proportions = np.array([p * (len(inds)) for p in proportions])
        proportions = np.floor(proportions).astype(int)
        # distribute remainder
        rem = len(inds) - proportions.sum()
        for i in range(rem):
            proportions[i % num_clients] += 1
        start = 0
        for i in range(num_clients):
            cnt = proportions[i]
            if cnt > 0:
                client_indices[i].extend(inds[start:start+cnt].tolist())
                start += cnt
    # ensure min_size
    for i in range(num_clients):
        if len(client_indices[i]) < min_size:
            # fill with random picks
            extras = rng.choice(len(train_targets), size=min_size - len(client_indices[i]), replace=False)
            client_indices[i].extend(extras.tolist())
    return client_indices

def get_client_loaders(train_dataset, indices_list, batch_size=32):
    loaders = []
    for inds in indices_list:
        sub = Subset(train_dataset, inds)
        loaders.append(DataLoader(sub, batch_size=batch_size, shuffle=True))
    return loaders

def get_test_loader(test_dataset, batch_size=128):
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
