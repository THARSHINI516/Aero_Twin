"""
AeroTwin - preprocessing utilities (Week 1)
============================================

This module prepares training data for the basic temperature-prediction
neural network.

IMPORTANT - DATA PROVENANCE
--------------------------
The experimental datasets in this project (LS-94 cascade, IR flat-plate,
PIV, anemometry) do NOT provide a dense, time-resolved 3D temperature
field (X, Y, Z, time -> temperature). Therefore, for the Week 1
demonstration, the training data are **SYNTHETIC**, generated from an
exact analytical solution of the 3D heat equation documented below.

These synthetic values are NOT real turbine measurements. They exist
only to prove that the data pipeline, network, training and testing
code all work. Real experimental data (LS94 blade-surface temperatures,
IR flat-plate temperatures) are catalogued in DATASET_INVENTORY.md for
use in later weeks.

HEAT EQUATION (simple explanation)
----------------------------------
The 3D heat equation describes how temperature T evolves in space and
time inside a solid:

    dT/dt = alpha * ( d2T/dx2 + d2T/dy2 + d2T/dz2 )

- dT/dt      : how fast temperature changes at a point.
- alpha      : thermal diffusivity (how quickly the material conducts
               heat; larger alpha = heat spreads faster).
- d2T/dx2... : the "curvature" of the temperature profile. Where the
               temperature profile is curved, heat flows to smooth it
               out.

In 2D it is the same idea without the z-term. Intuition: temperature
at any point drifts toward the average of its neighbours; sharp spikes
decay over time.

DOCUMENTED ANALYTICAL SOLUTION USED FOR SYNTHETIC DATA
-------------------------------------------------------
For a rectangular domain (0,Lx)x(0,Ly)x(0,Lz) with insulated (zero-
gradient) boundaries and a chosen initial shape, separation of
variables gives (single-mode example):

    T(x,y,z,t) = T_base
                 + A * sin(pi*x/Lx) * sin(pi*y/Ly) * sin(pi*z/Lz)
                     * exp(-alpha*pi^2*(1/Lx^2+1/Ly^2+1/Lz^2)*t)

This is an exact solution of the 3D heat equation: the spatial sine
pattern simply decays exponentially with time. We superimpose a
linear steady background gradient (a simple steady-state solution of
the heat equation with a source term) to make the mapping richer:

    T(x,y,z,t) = T_base + g_x*x + g_y*y + g_z*z  (steady part)
                 + A1*sin(pi*x/Lx)*sin(pi*y/Ly)*sin(pi*z/Lz)*exp(-decay*t)
                 + A2*sin(2*pi*x/Lx)*sin(pi*y/Ly)*exp(-decay2*t)

All constants below are documented and dimensionless for Week 1
(demo domain: unit cube, time in [0, 1]).
"""

import numpy as np

# ----------------------------------------------------------------------------
# Domain and physical constants used by the synthetic generator.
# NOTE: dimensionless demo values, not real engine conditions.
# ----------------------------------------------------------------------------
DOMAIN = {
    "Lx": 1.0, "Ly": 1.0, "Lz": 1.0,       # unit cube (dimensionless)
    "t_min": 0.0, "t_max": 1.0,             # time range (dimensionless)
    "alpha": 0.05,                          # thermal diffusivity (demo value)
    "T_base": 300.0,                        # base temperature, "K-like"
    "gx": 40.0, "gy": -25.0, "gz": 15.0,    # steady background gradient
    "A1": 60.0, "A2": 25.0,                # amplitudes of decaying modes
}


def decay_rate_1(alpha: float, Lx: float, Ly: float, Lz: float) -> float:
    """Decay rate of the first (1,1,1) eigenmode: alpha*pi^2*(...)."""
    return alpha * (np.pi ** 2) * (1.0 / Lx ** 2 + 1.0 / Ly ** 2 + 1.0 / Lz ** 2)


def decay_rate_2(alpha: float, Lx: float, Ly: float) -> float:
    """Decay rate of the second (2,1,0) eigenmode."""
    return alpha * (np.pi ** 2) * (4.0 / Lx ** 2 + 1.0 / Ly ** 2)


def synthetic_temperature(x, y, z, t):
    """
    Exact analytical heat-equation solution used as SYTHETIC ground truth.

    Parameters
    ----------
    x, y, z : array-like in [0, 1]  (dimensionless space coordinates)
    t       : array-like in [0, 1]  (dimensionless time)

    Returns
    -------
    numpy.ndarray : synthetic temperature (K-like, dimensionless demo)
    """
    p = DOMAIN
    mode1 = (p["A1"]
             * np.sin(np.pi * x / p["Lx"])
             * np.sin(np.pi * y / p["Ly"])
             * np.sin(np.pi * z / p["Lz"])
             * np.exp(-decay_rate_1(p["alpha"], p["Lx"], p["Ly"], p["Lz"]) * t))
    mode2 = (p["A2"]
             * np.sin(2.0 * np.pi * x / p["Lx"])
             * np.sin(np.pi * y / p["Ly"])
             * np.exp(-decay_rate_2(p["alpha"], p["Lx"], p["Ly"]) * t))
    return p["T_base"] + p["gx"] * x + p["gy"] * y + p["gz"] * z + mode1 + mode2


def generate_dataset(n_samples: int = 20000, seed: int = 42, noise_std: float = 0.5):
    """
    Build the Week-1 SYNTHETIC training dataset.

    Random (x, y, z, t) points are sampled uniformly and labelled with
    the analytical solution above, plus small Gaussian sensor-like noise.

    Returns (inputs ndarray [N,4], labels ndarray [N,1]).
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, DOMAIN["Lx"], n_samples)
    y = rng.uniform(0.0, DOMAIN["Ly"], n_samples)
    z = rng.uniform(0.0, DOMAIN["Lz"], n_samples)
    t = rng.uniform(DOMAIN["t_min"], DOMAIN["t_max"], n_samples)
    labels = synthetic_temperature(x, y, z, t)
    if noise_std > 0:
        labels = labels + rng.normal(0.0, noise_std, n_samples)
    inputs = np.column_stack([x, y, z, t])
    return inputs.astype(np.float32), labels.reshape(-1, 1).astype(np.float32)


class MinMaxScaler:
    """
    Minimal min-max scaler to [0, 1] for inputs and labels.

    Kept hand-rolled (no sklearn dependency). `inverse_transform` lets us
    convert network outputs back to physical temperature units.
    """

    def fit(self, data: np.ndarray):
        self.data_min = data.min(axis=0)
        self.data_max = data.max(axis=0)
        # Avoid divide-by-zero for constant columns
        self.span = np.where(self.data_max - self.data_min == 0,
                             1.0, self.data_max - self.data_min)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.data_min) / self.span

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * self.span + self.data_min


def make_dataloaders(n_samples: int = 20000, batch_size: int = 256,
                     train_fraction: float = 0.8, seed: int = 42):
    """
    Create PyTorch DataLoaders from the synthetic dataset.

    Returns (train_loader, val_loader, in_scaler, out_scaler).
    """
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    inputs, labels = generate_dataset(n_samples=n_samples, seed=seed)
    n_train = int(train_fraction * len(inputs))

    # Fit scalers on the TRAINING split only (good practice).
    in_scaler = MinMaxScaler().fit(inputs[:n_train])
    out_scaler = MinMaxScaler().fit(labels[:n_train])

    x_all = in_scaler.transform(inputs)
    y_all = out_scaler.transform(labels)

    train_ds = TensorDataset(torch.tensor(x_all[:n_train]),
                             torch.tensor(y_all[:n_train]))
    val_ds = TensorDataset(torch.tensor(x_all[n_train:]),
                            torch.tensor(y_all[n_train:]))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, in_scaler, out_scaler


# ----------------------------------------------------------------------------
# Real-data preview (NOT used for training in Week 1)
# ----------------------------------------------------------------------------
def parse_ls94_thermal_file(path):
    """
    Parse one LS-94 heat-transfer test file (REAL experimental data).

    Extracts, per blade side, the surface abscissa S [mm], the initial
    wall temperature Tw_in [K] and the convective coefficient
    h [W/m^2K]. This is 1D-along-surface data; a full (X, Y, Z, t)
    mapping needs the cascade geometry and is planned for a later week.

    Returns a dict: {"test_id": ..., "suction": [(S, Tw, h), ...],
                     "pressure": [(S, Tw, h), ...]}.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        lines = [ln.rstrip() for ln in fh if ln.strip()]

    result = {"test_id": None, "suction": [], "pressure": []}
    section = None  # None -> "suction" -> "pressure"
    for ln in lines:
        if ln.startswith("TF"):
            result["test_id"] = ln.split()[0]
        if ln.strip().startswith("Suction"):
            section = "suction"
            continue
        if ln.strip().startswith("Pressure"):
            section = "pressure"
            continue
        # Data rows contain BOTH sides: "S Tw h" (suction) then "S Tw h" (pressure)
        parts = ln.split()
        if len(parts) == 6 and section is not None:
            try:
                result["suction"].append(tuple(float(p) for p in parts[:3]))
                result["pressure"].append(tuple(float(p) for p in parts[3:]))
            except ValueError:
                pass
    return result
