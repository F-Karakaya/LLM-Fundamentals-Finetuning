import json
import matplotlib.pyplot as plt
import os

LOG_FILE = "training/train_logs.txt"
OUTPUT_PLOT = "outputs/plots/loss_curve.png"

def plot_loss():
    if not os.path.exists(LOG_FILE):
        print(f"Log file {LOG_FILE} not found.")
        return

    with open(LOG_FILE, 'r') as f:
        logs = json.load(f)

    # Extract loss
    steps = []
    losses = []
    
    for entry in logs:
        if "loss" in entry and "step" in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])

    if not steps:
        print("No loss data found in logs.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses, label="Training Loss", color="orange")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(OUTPUT_PLOT), exist_ok=True)
    plt.savefig(OUTPUT_PLOT)
    print(f"Loss plot saved to {OUTPUT_PLOT}")

if __name__ == "__main__":
    plot_loss()
