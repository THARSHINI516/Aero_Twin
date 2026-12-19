# AeroTwin – PINN Loss Functions

**Version:** 0.1.0  
**Implementation:** `app/pinn/physics_loss.py`

---

## 1. Total Loss

```
L_total = w_data · L_data  +  w_pde · L_pde  +  w_bc · L_bc  +  w_ic · L_ic
```

`w_ic = 0.0` for all current problems (steady-state only — no transient data confirmed).

### Default weights

| Component | Default weight | Rationale |
|-----------|---------------|-----------|
| w_data | 1.0 | Data fidelity |
| w_pde | 1.0 | PDE residual (physics constraint) |
| w_bc | 10.0 | Stronger enforcement of hard BCs |
| w_ic | 0.0 | Disabled — no transient data |

Weights are configurable per `PINNConfig` instance.

---

## 2. Data Loss

```
L_data = (1 / N_d) · Σᵢ [T_pred(xᵢ) − T_data(xᵢ)]²
```

- N_d: number of data collocation points
- T_pred: PINN output at point xᵢ
- T_data: measured or CFD-computed value at xᵢ

**Per-config data columns:**

| Config | Input | Target |
|--------|-------|--------|
| A EEE-HPT surface | (S_mm, R_mm) | Twall_K, Tadb_K |
| B EEE-HPT throughflow | (Xav_mm, Rav_mm) | Ts_K, Ps_kNm2, Cx_ms, Cu_ms, Cw_ms |
| C IR effectiveness | (x/D, y/D) | eta_IR |
| D LS94 surface | (S_mm,) | Tw_in_K, h_Wm2K |

---

## 3. PDE Residual Loss

```
L_pde = (1 / N_r) · Σⱼ R(T_pred(xⱼ), xⱼ)²
```

- N_r: number of PDE collocation points (interior domain)
- R: governing equation residual (zero when PDE is exactly satisfied)

### Per-config PDE residuals

**Config A — 2-D Laplace on blade surface:**
```
R_A(S, R) = ∂²T/∂S²  +  ∂²T/∂R²
```

**Config B — Total enthalpy flux conservation:**
```
R_B(X, R) = ∂(ρ Cx Tt)/∂X  +  ∂(ρ Cw Tt)/∂R
```
ρ derived: ρ = Ps/(R_gas · Ts), R_gas = 287.0 J/(kg·K) confirmed.

**Config C — Soft advection-diffusion (D_eff unconfirmed):**
```
R_C(x/D, y/D) = ∂η/∂(x/D)  −  D_eff · [∂²η/∂(x/D)²  +  ∂²η/∂(y/D)²]
```
Default: `weight_pde = 0.0` until D_eff is validated.

**Config D — 1-D Laplace along arc:**
```
R_D(S) = d²T/dS²
```

All second derivatives computed via PyTorch `autograd` at training time.

---

## 4. Boundary Condition Loss

```
L_bc = (1 / N_b) · Σₖ BC_residual(T_pred(xₖ), xₖ)²
```

Each boundary condition type produces one BC residual tensor.
Multiple BC terms can be combined with sub-weights.

### BC residual types (implemented in `app/pinn/boundary_conditions.py`)

#### 4.1 Dirichlet (prescribed temperature)
```
R_Dirichlet = T_pred  −  T_data
```
Used when T_wall is directly measured (EEE-HPT LOAD, LS94 HT files).

#### 4.2 Neumann zero-flux (adiabatic wall)
```
R_Neumann = ∂T/∂n  =  0
```
Confirmed for EEE-HPT: wall heat flux = 0.0 (EEE-HPT-0.INOUT).

#### 4.3 Robin convective BC
```
R_Robin = −k · ∂T/∂n  −  h · (T_ref − T_pred)
```
- k: blade thermal conductivity [W/(m·K)] — **REQUIRED, not in files**
- h: measured heat-transfer coefficient from LOAD or LS94 HT files
- T_ref: T_adb (EEE-HPT) or T₀₁ (LS94)

#### 4.4 Inlet temperature
```
R_inlet = T_pred(x_inlet)  −  T₀
```
T₀ = 1587.17 K for EEE-HPT (confirmed).

#### 4.5 Adiabatic wall (EEE-HPT)
```
R_adiabatic = T_pred  −  T_adb
```
T_adb from LOAD file column `Tadb_K`.

#### 4.6 Film-cooling effectiveness (IR_data)
```
R_effectiveness = η_pred  −  η_data
```
η_data from column `eta_IR` in DAT files (dimensionless [0, 1]).

---

## 5. Initial Condition Loss

```
L_ic = 0    (weight_ic = 0.0 for all current configurations)
```

No time-resolved data confirmed in any dataset. If transient data becomes
available, implement `ic_residual()` in `app/pinn/initial_conditions.py`
and set `weight_ic > 0` in the relevant `PINNConfig`.

---

## 6. Loss Scaling and Stability

### Why weight_bc = 10.0 (default):
Boundary conditions carry stronger physical constraints than the interior
PDE regularity. Higher BC weight prevents the network from satisfying
the PDE residual while violating known boundary values.

### Non-dimensionalisation before computing losses:

| Config | T normalisation | Coordinate normalisation |
|--------|----------------|-------------------------|
| A | T / T_ref (1587.17 K) | S / L_ref, R / L_ref when L_ref known |
| B | T / T_ref (1587.17 K) | X, R used as-is (mm scale) |
| C | η dimensionless [0,1] | x/D, y/D already normalised |
| D | T / T₀₁ (per test case) | S / max(S) |

### Gradient computation:
All PDE residuals use PyTorch `autograd.grad()` with `create_graph=True`
to allow backpropagation through the second derivative computation.

---

## 7. Loss Function API

```python
from app.pinn.physics_loss import PINNLoss, total_loss_numpy

# PyTorch version (for training)
loss_fn = PINNLoss(config)
total, components = loss_fn.compute(
    data_residuals=[T_pred - T_data],
    pde_residuals=[R_pde_at_collocation_pts],
    bc_residuals=[R_dirichlet, R_adiabatic],
    bc_sub_weights=[1.0, 1.0],
)
total.backward()

# NumPy version (for testing)
total, components = total_loss_numpy(
    T_pred, T_data, pde_residuals, bc_residuals,
    weight_data=1.0, weight_pde=1.0, weight_bc=10.0,
)
```

`LossComponents` dataclass exposes: `loss_data`, `loss_pde`, `loss_bc`,
`loss_ic`, `loss_total`, `extras` (dict of named sub-components).
