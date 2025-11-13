# client.py
# Client class: performs local training and can simulate simple attacks.

import copy
import torch
import torch.nn as nn

class Client:
    def __init__(self, client_id, dataloader, device="cpu", attack_config=None):
        self.id = client_id
        self.dataloader = dataloader
        self.device = device
        self.attack_config = attack_config or {"type": "none"}

    def train_local(self, global_state_dict, epochs=1, lr=1e-3):
        """
        Train a local copy and return updated state_dict (CPU tensors).
        """
        model = copy.deepcopy(self._build_model_like(global_state_dict)).to(self.device)
        model.load_state_dict(global_state_dict)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for xb, yb in self.dataloader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                out = model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
        updated = {k: v.cpu() for k, v in model.state_dict().items()}
        # optionally apply attack
        updated = self._apply_attack(global_state_dict, updated)
        return updated

    def _build_model_like(self, state_dict):
        # Build model by inspecting weights shape (assumes TinyCNN)
        # Import locally to avoid circular import at module level.
        from .model import TinyCNN
        m = TinyCNN()
        return m

    def _apply_attack(self, global_state, updated_state):
        a = self.attack_config
        t = a.get("type", "none")
        if t == "none":
            return updated_state
        # Convert to param vector, compute delta, apply manipulation, then reconstruct
        with torch.no_grad():
            # compute delta tensors
            delta = {}
            for k in updated_state.keys():
                delta[k] = updated_state[k] - global_state[k].cpu()
            if t == "scale":
                c = a.get("scale", 5.0)
                for k in delta:
                    delta[k] = delta[k] * c
            elif t == "noise":
                sigma = a.get("sigma", 0.5)
                for k in delta:
                    delta[k] = delta[k] + torch.randn_like(delta[k]) * sigma * torch.norm(delta[k])
            elif t == "flip_labels":
                # label-flip implemented by retraining would be better; here we crudely negate deltas
                for k in delta:
                    delta[k] = -delta[k]
            # reconstruct updated_state
            for k in updated_state:
                updated_state[k] = global_state[k].cpu() + delta[k]
        return updated_state
