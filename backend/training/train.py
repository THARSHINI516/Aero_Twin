"""
AeroTwin - training script (Week 1)
===================================

Trains the basic TemperatureNet on the SYNTHETIC heat-equation dataset
(see utils/preprocessing.py for the fully documented generator) and
saves:

    outputs/temperature_model.pt      model weights
    outputs/scalers.npz               input/output scaler parameters
    outputs/training_report.txt       final metrics
    data/processed/                   dataset summary info

Run from the backend folder:
    python training/train.py
or from the project root:
    python backend/training/train.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Allow running from both backend/ and the project root.
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.temperature_model import TemperatureNet, count_parameters  # noqa: E402
from utils.preprocessing import make_dataloaders, DOMAIN  # noqa: E402

# Training hyper-parameters (deliberately simple for Week 1)
EPOCHS = 200
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
N_SAMPLES = 20000
SEED = 42

OUTPUT_DIR = BACKEND_DIR / "outputs"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"


def train_model(verbose: bool = True) -> dict:
    """Train the Week-1 network end-to-end and save artefacts."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_loader, val_loader, in_scaler, out_scaler = make_dataloaders(
        n_samples=N_SAMPLES, batch_size=BATCH_SIZE, seed=SEED)

    model = TemperatureNet()
    if verbose:
        print(f"Model parameters: {count_parameters(model)}")
        print("Data: SYNTHETIC, from an exact analytical heat-equation solution")
        print(f"Domain: unit cube, t in [0, {DOMAIN['t_max']}] (dimensionless demo)")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()  # Week 2 will add the physics residual here.

    best_val = float("inf")
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += criterion(model(xb), yb).item() * len(xb)
        val_loss /= len(val_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss})
        best_val = min(best_val, val_loss)

        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(f"Epoch {epoch:3d} | train MSE {train_loss:.6f} | "
                  f"val MSE {val_loss:.6f}")

    # ---- Save artefacts --------------------------------------------------
    OUTPUT_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), OUTPUT_DIR / "temperature_model.pt")
    np.savez(OUTPUT_DIR / "scalers.npz",
             in_min=in_scaler.data_min, in_span=in_scaler.span,
             out_min=out_scaler.data_min, out_span=out_scaler.span)

    # Convert normalised validation MSE back to temperature units (K-like).
    val_rmse_K = float(np.sqrt(val_loss) * out_scaler.span[0])

    report = {
        "model": "TemperatureNet (basic MLP, 4-64-64-64-1, tanh)",
        "data": "SYNTHETIC - analytical 3D heat-equation solution (NOT real turbine data)",
        "domain": DOMAIN,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "final_train_mse_normalised": train_loss,
        "final_val_mse_normalised": val_loss,
        "val_rmse_temperature_units": val_rmse_K,
        "n_parameters": count_parameters(model),
    }
    with open(OUTPUT_DIR / "training_report.txt", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(PROCESSED_DIR / "training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh)

    if verbose:
        print(f"\nFinal validation RMSE: {val_rmse_K:.3f} (temperature units, synthetic)")
        print(f"Saved model to {OUTPUT_DIR / 'temperature_model.pt'}")
    return report


if __name__ == "__main__":
    train_model()
