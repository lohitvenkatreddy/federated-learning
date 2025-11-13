# run_experiment.py
# Small CLI-style runner to perform a quick federated run locally (CPU-friendly).
# This is used by the Flask endpoint and for standalone testing.

from federation.data_utils import load_cifar10, get_client_loaders, get_test_loader, dirichlet_split
from federation.client import Client
from federation.server_core import Server
from utils import set_seed
import torch
import time

def quick_run(num_clients=5, samples_per_client=1000, rounds=10, local_epochs=1, aggregator="fedavg", noniid_alpha=None):
    device = "cpu"
    set_seed(42)
    train, test = load_cifar10()
    # simple split: take first num_clients*samples_per_client samples for speed
    if noniid_alpha is None:
        # IID split
        total_needed = num_clients * samples_per_client
        indices = list(range(total_needed))
        client_inds = [indices[i*samples_per_client:(i+1)*samples_per_client] for i in range(num_clients)]
    else:
        # use dirichlet split over the entire train set (fast-ish)
        targets = np.array(train.targets)
        client_inds = dirichlet_split(targets, num_clients=num_clients, alpha=noniid_alpha, seed=42)
        # trim to samples_per_client if too many
        for i in range(num_clients):
            if len(client_inds[i]) > samples_per_client:
                client_inds[i] = client_inds[i][:samples_per_client]

    client_loaders = get_client_loaders(train, client_inds, batch_size=32)
    test_loader = get_test_loader(test, batch_size=128)

    # build client objects
    clients = [Client(client_id=i, dataloader=client_loaders[i], device=device) for i in range(num_clients)]

    server = Server(test_loader=test_loader, client_loaders=client_loaders, device=device, config={"seed":42, "lr":1e-3})
    server.attach_clients(clients)

    # Example: mark client 1 as malicious with scale attack
    attacks = {1: {"type": "scale", "scale": 5.0}}  # change as needed
    print("Starting federated run (quick)...")
    t0 = time.time()
    history = server.run(rounds=rounds, sample_frac=0.6, local_epochs=local_epochs, aggregator=aggregator, attacks=attacks, detect=True)
    print("Done. Time:", time.time()-t0)
    return history

if __name__ == "__main__":
    quick_run()
