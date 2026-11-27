#!/usr/bin/env python
# coding: utf-8

# Test_Hybrid_FNN.py — evaluation of the released inductor performance model
# (hybrid "analytical model + FNN", Sec. II-C of the paper).
#
# Model structure (identical to the shipped weights best_model_Hybrid_FNN.pth):
#   L  tower  9-105-106-22-1
#   Pw tower  9-114-69-105-46-1
#   Pc tower  9-49-73-123-23-1
#   forward output = analytic baseline (log10 + standardized) + residual
#
# Evaluation data: ../1_Data_Generator/Dataset/Test_5000.csv — the independent
# test set of ~5,000 new samples whose input-variable step sizes differ from
# the 20,000-sample training dataset (Sec. II-D of the paper).
#
# Outputs: test_result_output.csv (inputs + true + predicted + relative errors),
#          Error_Distribution.png and scatter_results.png (paper Figs. 5-6 style).

import os

import numpy as np
import pandas as pd
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import scoreatpercentile
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from analytic_model import analytic_inductor_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "best_model_Hybrid_FNN.pth")
TEST_CSV = os.path.join(BASE_DIR, "..", "1_Data_Generator", "Dataset", "Test_5000.csv")

# allow loading the StandardScaler objects stored inside the checkpoint
torch.serialization.add_safe_globals([StandardScaler])

# === device (GPU if available) ===
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

print("Using device:", device)


def inverse_preprocess(x_scaled, input_scaler):
    """(batch, 9) standardized log10 inputs -> raw inputs."""
    x_scaled_np = x_scaled.detach().cpu().numpy()
    x_log = input_scaler.inverse_transform(x_scaled_np)
    x_raw = np.empty_like(x_log)
    for j in range(9):
        x_raw[:, j] = 10 ** x_log[:, j] - 1e-8
    return x_raw


# === model definition (three residual towers + analytic baseline) ===
class Net(nn.Module):
    def __init__(self, input_scaler, output_scalers):
        super(Net, self).__init__()
        self.input_scaler = input_scaler
        self.output_scalers = output_scalers

        self.branch_L = nn.Sequential(
            nn.Linear(9, 105),   # inductance branch
            nn.ReLU(),
            nn.Linear(105, 106),
            nn.ReLU(),
            nn.Linear(106, 22),
            nn.ReLU(),
            nn.Linear(22, 1),    # L residual
        )

        self.branch_Pw = nn.Sequential(
            nn.Linear(9, 114),   # winding-loss branch
            nn.ReLU(),
            nn.Linear(114, 69),
            nn.ReLU(),
            nn.Linear(69, 105),
            nn.ReLU(),
            nn.Linear(105, 46),
            nn.ReLU(),
            nn.Linear(46, 1),    # Pw residual
        )

        self.branch_Pc = nn.Sequential(
            nn.Linear(9, 49),    # core-loss branch
            nn.ReLU(),
            nn.Linear(49, 73),
            nn.ReLU(),
            nn.Linear(73, 123),
            nn.ReLU(),
            nn.Linear(123, 23),
            nn.ReLU(),
            nn.Linear(23, 1),    # Pc residual
        )

    def forward(self, x):
        L_delta = self.branch_L(x)
        Pw_delta = self.branch_Pw(x)
        Pc_delta = self.branch_Pc(x)

        x_raw = inverse_preprocess(x, self.input_scaler)
        # --- analytic baseline ---
        y_analytic = analytic_inductor_model(x_raw)  # (batch, 3)
        y_analytic_log = np.log10(y_analytic + 1e-8)
        y_analytic_scaled = np.column_stack([
            self.output_scalers[i].transform(y_analytic_log[:, i].reshape(-1, 1))
            for i in range(3)
        ])
        y_analytic_scaled = torch.from_numpy(y_analytic_scaled).to(x.device).float()
        # --- final output = analytic baseline + residual ---
        L = L_delta + y_analytic_scaled[:, 0:1]
        Pw = Pw_delta + y_analytic_scaled[:, 1:2]
        Pc = Pc_delta + y_analytic_scaled[:, 2:3]

        return torch.cat([L, Pw, Pc], dim=1)


# === load the trained model ===
checkpoint = torch.load(CKPT_PATH, map_location=device, weights_only=False)
input_scaler = checkpoint["input_scaler"]
output_scalers = checkpoint["output_scalers"]
net = Net(input_scaler, output_scalers)
net.load_state_dict(checkpoint["model_state"])
net.eval()

# === load the independent test data (inputs + FEA outputs) ===
data = pd.read_csv(TEST_CSV)

input_columns = [0, 1, 2, 3, 4, 5, 6, 8, 9]   # c,dc1,dc2,f,ht,i,lg1,Nx,Ny
output_columns = [11, 12, 13]                 # L[uH], Pw[W], Pc[W]

X_raw = data.iloc[:, input_columns].values.astype(np.float32)
Y_true_raw = data.iloc[:, output_columns].values.astype(np.float32)

# === log10 transform (inputs) ===
X_raw[:, 0:9] = np.log10(X_raw[:, 0:9])

# === standardization ===
X_scaled = input_scaler.transform(X_raw)
X_tensor = torch.FloatTensor(X_scaled)

# === inference ===
with torch.no_grad():
    Y_pred_scaled = net(X_tensor).numpy()

# === inverse standardization + undo log10 ===
Y_pred = np.zeros_like(Y_pred_scaled)
for i in range(3):
    log_pred = output_scalers[i].inverse_transform(Y_pred_scaled[:, i].reshape(-1, 1)).flatten()
    Y_pred[:, i] = 10 ** log_pred

Y_true = Y_true_raw.copy()

# === error statistics ===
rel_error = np.abs(Y_true - Y_pred) / (Y_true + 1e-12) * 100
output_names = ["L(uH)", "Pw(W)", "Pc(W)"]

summary = {}
p95_list = []
for i in range(3):
    p95_val = scoreatpercentile(rel_error[:, i], 95)
    p95_list.append(p95_val)

    print(f"\n{output_names[i]} relative error:")
    print(f"  Mean: {np.mean(rel_error[:, i]):.2f}%")
    print(f"  RMS:  {np.sqrt(np.mean(rel_error[:, i] ** 2)):.2f}%")
    print(f"  Max:  {np.max(rel_error[:, i]):.2f}%")
    print(f"  95th percentile: {p95_val:.2f}%")
    print(f"  R2:   {r2_score(Y_true[:, i], Y_pred[:, i]):.4f}")

    summary[output_names[i]] = {
        "Mean(%)": round(np.mean(rel_error[:, i]), 2),
        "RMS(%)": round(np.sqrt(np.mean(rel_error[:, i] ** 2)), 2),
        "Max(%)": round(np.max(rel_error[:, i]), 2),
        "P95(%)": round(p95_val, 2),
        "R2": round(r2_score(Y_true[:, i], Y_pred[:, i]), 4),
    }

mean_p95 = np.mean(p95_list)
print(f"\nMean 95th Percentile Error = {mean_p95:.3f}% "
      f"(L={p95_list[0]:.3f}%, Pw={p95_list[1]:.3f}%, Pc={p95_list[2]:.3f}%)")

# === save full results to CSV (inputs + true + predicted + errors) ===
result_df = pd.DataFrame()
result_df["dc1"] = data.iloc[:, 1].values
result_df["dc2"] = data.iloc[:, 2].values
result_df["ht"] = data.iloc[:, 4].values
result_df["lg1"] = data.iloc[:, 6].values
result_df["Nx"] = data.iloc[:, 8].values
result_df["Ny"] = data.iloc[:, 9].values
result_df["c"] = data.iloc[:, 0].values
result_df["f"] = data.iloc[:, 3].values
result_df["i"] = data.iloc[:, 5].values

result_df["L_true(uH)"] = Y_true[:, 0]
result_df["Pw_true(W)"] = Y_true[:, 1]
result_df["Pc_true(W)"] = Y_true[:, 2]

result_df["L_pred(uH)"] = Y_pred[:, 0]
result_df["Pw_pred(W)"] = Y_pred[:, 1]
result_df["Pc_pred(W)"] = Y_pred[:, 2]

result_df["L_rel_err(%)"] = rel_error[:, 0]
result_df["Pw_rel_err(%)"] = rel_error[:, 1]
result_df["Pc_rel_err(%)"] = rel_error[:, 2]

result_df.to_csv(os.path.join(BASE_DIR, "test_result_output.csv"), index=False)
print("\nFull test results saved to test_result_output.csv")

# ==========================
# plot settings (paper style)
# ==========================
mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.size"] = 6
mpl.rcParams["axes.linewidth"] = 0.4
mpl.rcParams["savefig.dpi"] = 600
mpl.rcParams["figure.dpi"] = 300
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

# ==========================
# error-distribution histograms (paper Fig. 5 style)
# ==========================
fig, axes = plt.subplots(1, 3, figsize=(4, 1.2), dpi=600)
for i in range(3):
    ax = axes[i]

    ax.hist(rel_error[:, i], bins=30, edgecolor="black", alpha=0.7, label="Data")

    mean_err = np.mean(rel_error[:, i])
    p95_err = p95_list[i]
    max_err = np.max(rel_error[:, i])

    ax.axvline(mean_err, color="blue", linestyle="-", linewidth=0.8,
               label=f"Mean: {mean_err:.2f}%")
    ax.axvline(p95_err, color="green", linestyle="-.", linewidth=0.8,
               label=f"95%: {p95_err:.2f}%")
    ax.axvline(max_err, color="red", linestyle="--", linewidth=0.8,
               label=f"Max: {max_err:.2f}%")

    ax.set_xlabel("Error (%)", fontsize=8)
    ax.tick_params(axis="both", labelsize=6, width=0.4, length=1.5)
    ax.legend(fontsize=5, loc="upper right", frameon=False, handlelength=1.5)

plt.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.3)
plt.savefig(os.path.join(BASE_DIR, "Error_Distribution.png"), dpi=600, bbox_inches="tight")
plt.close()

# ==========================
# predicted-vs-true scatter plots (paper Fig. 6 style)
# ==========================
fig, axes = plt.subplots(1, 3, figsize=(4, 1.2), dpi=600)
for i in range(3):
    ax = axes[i]

    ax.scatter(Y_true[:, i], Y_pred[:, i], s=4, alpha=0.6, edgecolor="none")

    min_val = min(Y_true[:, i].min(), Y_pred[:, i].min())
    max_val = max(Y_true[:, i].max(), Y_pred[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val],
            color="red", linestyle="--", linewidth=0.8)

    ax.set_xlabel(r"$Y_{\mathrm{true}}$", fontsize=8)
    if i == 0:
        ax.set_ylabel(r"$Y_{\mathrm{pred}}$", fontsize=8)
    else:
        ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=6, width=0.4, length=1.5)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.set_aspect("equal", adjustable="box")

plt.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.3)
plt.savefig(os.path.join(BASE_DIR, "scatter_results.png"), dpi=600, bbox_inches="tight")
plt.close()

print("Figures saved: Error_Distribution.png, scatter_results.png")
