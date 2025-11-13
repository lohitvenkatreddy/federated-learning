# server_core.py
# Orchestrates rounds: sampling, sending, collecting, detecting, aggregating, evaluating.

import time
import torch
import random
import os
from .model import get_model
from .aggregator import fedavg, coordinate_median, trimmed_mean, l2_clip_and_avg
from .detection import detect_by_cosine
from .metrics import evaluate_accuracy
from utils import set_seed, save_metrics_csv


class Server:
    def __init__(self, test_loader, client_loaders, device="cpu", config=None):
        self.device = device
        self.test_loader = test_loader
        self.client_loaders = client_loaders  # list of DataLoader for clients
        self.num_clients = len(client_loaders)
        self.config = config or {}
        set_seed(self.config.get("seed", 42))
        self.global_model = get_model(device=self.device)
        self.round = 0
        self.history = []
        self.run_id = int(time.time())
        # simple mapping of client objects will be created externally as Client instances
        self.clients = []  # to be filled with Client instances

    def attach_clients(self, client_objs):
        assert len(client_objs) == self.num_clients
        self.clients = client_objs

    def _select_clients(self, sample_frac=0.6):
        k = max(1, int(self.num_clients * sample_frac))
        return random.sample(self.clients, k)

    def run(self, rounds=10, sample_frac=0.6, local_epochs=1, aggregator="fedavg", attacks=None, detect=True):
        """
        runs federated training for `rounds`.
        attacks: dict mapping client_id -> attack_config (optional)
        """
        attacks = attacks or {}
        for r in range(1, rounds+1):
            self.round = r
            selected = self._select_clients(sample_frac)
            updates = []
            client_ids = []
            # Collect local updates
            global_state = {k: v.cpu() for k, v in self.global_model.state_dict().items()}
            for c in selected:
                # set attack config if present
                if attacks.get(c.id):
                    c.attack_config = attacks[c.id]
                updated = c.train_local(global_state, epochs=local_epochs, lr=self.config.get("lr", 1e-3))
                updates.append(updated)
                client_ids.append(c.id)

            # Detection step: map client_id -> update
            id_update_map = {cid: upd for cid, upd in zip(client_ids, updates)}
            flagged = []
            cosines = {}
            if detect and len(updates) > 1:
                flagged, cosines = detect_by_cosine(id_update_map)
                # remove flagged updates
                filtered_updates = [u for cid,u in id_update_map.items() if cid not in flagged]
                if len(filtered_updates) == 0:
                    # if all flagged, fallback to all updates
                    filtered_updates = updates
            else:
                filtered_updates = updates

            # Aggregation
            if aggregator == "fedavg":
                new_state = fedavg(filtered_updates)
            elif aggregator == "median":
                new_state = coordinate_median(filtered_updates)
            elif aggregator == "trimmed":
                new_state = trimmed_mean(filtered_updates, trim_ratio=self.config.get("trim_ratio", 0.2))
            elif aggregator == "clipped":
                new_state = l2_clip_and_avg(filtered_updates, clip_norm=self.config.get("clip_norm", 2.0))
            else:
                new_state = fedavg(filtered_updates)

            # Update global model
            self.global_model.load_state_dict(new_state)

            # Evaluate
            acc = evaluate_accuracy(self.global_model, self.test_loader, device=self.device)
            record = {
                "round": r,
                "accuracy": acc,
                "num_selected": len(selected),
                "num_flagged": len(flagged),
                "flagged": flagged,
                "cosines_mean": float(sum(cosines.values())/len(cosines)) if cosines else None
            }
            self.history.append(record)
            print(f"[Round {r}] acc={acc:.4f}, selected={len(selected)}, flagged={len(flagged)}")
            # save metrics to CSV incrementally
            save_metrics_csv(self.history, run_id=self.run_id)
        return self.history
