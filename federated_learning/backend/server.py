# server.py
# Minimal Flask app to start a background federated run and poll status.

from flask import Flask, render_template, jsonify, request
import threading
from run_experiment import quick_run
import time
import os
import json

app = Flask(__name__, template_folder="../frontend/templates")

# shared status store (simple)
STATUS = {"running": False, "history": [], "last_update": None}

def _background_run(params):
    STATUS["running"] = True
    STATUS["history"] = []
    # call quick_run with params
    hist = quick_run(
        num_clients=params.get("num_clients", 5),
        samples_per_client=params.get("samples_per_client", 1000),
        rounds=params.get("rounds", 10),
        local_epochs=params.get("local_epochs", 1),
        aggregator=params.get("aggregator", "fedavg"),
        noniid_alpha=params.get("noniid_alpha", None)
    )
    STATUS["history"] = hist
    STATUS["running"] = False
    STATUS["last_update"] = time.time()

@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/run/start", methods=["POST"])
def start_run():
    if STATUS["running"]:
        return jsonify({"status":"already running"}), 400
    params = request.json or {}
    t = threading.Thread(target=_background_run, args=(params,))
    t.start()
    return jsonify({"status":"started"})

@app.route("/run/status")
def run_status():
    if STATUS["history"]:
        last = STATUS["history"][-1]
    else:
        last = {}
    return jsonify({"running": STATUS["running"], "last_round": last, "history_len": len(STATUS["history"])})

@app.route("/run/history")
def run_history():
    return jsonify(STATUS["history"])

if __name__ == "__main__":
    app.run(debug=True)
