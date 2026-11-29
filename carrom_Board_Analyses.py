import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

st.set_page_config(page_title="Carrom Board AI Optimizer", page_icon="🎯", layout="wide")

st.title("🎯 Carrom Board AI Optimizer — Kriging Surrogate Studio")
st.caption("2-Factor Gaussian Process ML Model (Striker Weight × Powder Blend)")

# 1. Train Wide-Spread Kriging Model
@st.cache_resource
def train_model():
    X_train = np.array([
        [-1.0, -1.0],
        [ 1.0, -1.0],
        [-1.0,  1.0],
        [ 1.0,  1.0],
        [ 0.0,  0.0],
    ], dtype=float)
    y_train = np.array([88.0, 96.0, 95.0, 84.0, 86.0], dtype=float)

    kernel = ConstantKernel(1.0, (1e-3, 100.0)) * Matern(
        length_scale=[2.8, 2.8],
        length_scale_bounds=(1.8, 12.0),
        nu=2.5
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=0.01,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=42
    )
    gp.fit(X_train, y_train)
    return gp, X_train

gp, X_train = train_model()

# 2. Sidebar Controls
st.sidebar.header("🎛️ Input Controls")
striker_pct = st.sidebar.slider("Striker Weight (% Heavy)", 0.0, 100.0, 82.0, step=0.5)
powder_pct = st.sidebar.slider("Powder Blend (% Talcum)", 0.0, 100.0, 68.0, step=0.5)
contour_count = st.sidebar.slider("Contour Line Density", 10, 40, 28, step=2)

# Convert % to coded [-1, +1]
p1_c = -1.0 + 2.0 * (striker_pct / 100.0)
p2_c = -1.0 + 2.0 * (powder_pct / 100.0)

mean_val, std_val = gp.predict([[p1_c, p2_c]], return_std=True)
shots = float(np.asarray(mean_val).item())
uncert = float(np.asarray(std_val).item())

# 3. KPI Metrics Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Shots", f"{shots:.2f} shots")
c2.metric("Uncertainty (±1σ)", f"±{uncert:.2f} shots")
c3.metric("Coded Inputs (P1, P2)", f"({p1_c:+.2f}, {p2_c:+.2f})")
rating = "🟢 OPTIMAL ZONE" if shots <= 86.5 else ("🟡 BALANCED / MID" if shots <= 91.5 else "🔴 AVOID MISMATCH")
c4.metric("Setup Rating", rating)

# 4. 200x200 Ultra-HD Contour Plots
grid_1d = np.linspace(-1.0, 1.0, 200)
P1, P2 = np.meshgrid(grid_1d, grid_1d)
X_grid = np.column_stack([P1.ravel(), P2.ravel()])
Y_pred, Y_std = gp.predict(X_grid, return_std=True)
Y_pred = Y_pred.reshape(P1.shape)
Y_std = Y_std.reshape(P1.shape)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=130)

cf1 = ax1.contourf(P1, P2, Y_pred, levels=80, cmap="RdYlGn_r", alpha=0.92)
cs1 = ax1.contour(P1, P2, Y_pred, levels=contour_count, colors="#1e293b", linewidths=0.7, alpha=0.75)
ax1.clabel(cs1, inline=True, fontsize=7, fmt="%.1f")
ax1.scatter(X_train[:, 0], X_train[:, 1], c="#0f172a", s=65, zorder=5)
ax1.plot([p1_c], [p2_c], marker="*", markersize=18, color="#2563eb", markeredgecolor="white", markeredgewidth=1.4, zorder=7)
ax1.set_title("1. Kriging Prediction (Mean Shots)", fontweight="bold")
ax1.set_xlabel("Striker Weight (% Heavy)")
ax1.set_ylabel("Powder Blend (% Talcum)")
ax1.set_xticks([-1, -0.5, 0, 0.5, 1])
ax1.set_xticklabels(["0% Light", "25%", "50% Mid", "75%", "100% Heavy"])
ax1.set_yticks([-1, -0.5, 0, 0.5, 1])
ax1.set_yticklabels(["0% Boric", "25%", "50/50", "75%", "100% Talcum"])
fig.colorbar(cf1, ax=ax1, shrink=0.85, label="Shots (Lower = Better)")

cf2 = ax2.contourf(P1, P2, Y_std, levels=80, cmap="YlOrRd", alpha=0.92)
cs2 = ax2.contour(P1, P2, Y_std, levels=contour_count, colors="#1e293b", linewidths=0.7, alpha=0.75)
ax2.clabel(cs2, inline=True, fontsize=7, fmt="%.2f")
ax2.scatter(X_train[:, 0], X_train[:, 1], c="#0f172a", s=65, zorder=5)
ax2.plot([p1_c], [p2_c], marker="*", markersize=18, color="#2563eb", markeredgecolor="white", markeredgewidth=1.4, zorder=7)
ax2.set_title("2. Prediction Uncertainty Map (±1σ)", fontweight="bold")
ax2.set_xlabel("Striker Weight (% Heavy)")
ax2.set_ylabel("Powder Blend (% Talcum)")
ax2.set_xticks([-1, -0.5, 0, 0.5, 1])
ax2.set_xticklabels(["0% Light", "25%", "50% Mid", "75%", "100% Heavy"])
ax2.set_yticks([-1, -0.5, 0, 0.5, 1])
ax2.set_yticklabels(["0% Boric", "25%", "50/50", "75%", "100% Talcum"])
fig.colorbar(cf2, ax=ax2, shrink=0.85, label="Uncertainty ±1σ (Shots)")

fig.tight_layout()
st.pyplot(fig)
