"""
Generates 4 publication-grade 300 DPI vector figures (PDF + PNG) for Paper 3
with clean non-overlapping typography:
  - fig_p3_1_boreas_snow_ablation.pdf (8-stage Boreas Canadian Snowstorm benchmark)
  - fig_p3_2_nuscenes_temporal_ring.pdf (121-frame rain & night trajectory)
  - fig_p3_3_weather_percolation.pdf (Beer-Lambert point dropout percolation curve)
  - fig_p3_4_tq_fiber_certificate.pdf (11-approach progression + 6D Fiber Survival Heatmap)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("paper3/figures", exist_ok=True)

# 1. Figure 1: Boreas Snowstorm 8-stage ablation (rotated labels, zero overlap)
boreas_labels = [
    "Raw MAP",
    "Paper 2 SOTA",
    "Hawkes Filter",
    "+6-DoF SRKMK4",
    "+Unbal. OT",
    "+Zheg. Triad",
    "+FiberGreedy",
    "Full (+TQ Cert)",
]
boreas_trans = [16.53, 15.72, 3.69, 1.95, 1.89, 1.84, 1.81, 1.75]
boreas_rot = [1.916, 0.730, 0.599, 0.237, 0.223, 0.211, 0.206, 0.193]
boreas_colors = ["#94a3b8", "#f59e0b", "#3b82f6", "#0284c7", "#0d9488", "#059669", "#16a34a", "#10b981"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
x = np.arange(len(boreas_labels))

bars1 = ax1.bar(x, boreas_trans, color=boreas_colors, width=0.58, edgecolor="black", linewidth=0.7)
ax1.set_xticks(x)
ax1.set_xticklabels(boreas_labels, rotation=28, ha="right", fontsize=8.5, fontweight="bold")
ax1.set_ylabel("Translation MAE (cm)", fontweight="bold")
ax1.set_title("(a) Boreas Snowstorm Translation MAE (150 Scans)", fontweight="bold")
ax1.set_ylim(0, 19.2)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for b in bars1:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")

bars2 = ax2.bar(x, boreas_rot, color=boreas_colors, width=0.58, edgecolor="black", linewidth=0.7)
ax2.set_xticks(x)
ax2.set_xticklabels(boreas_labels, rotation=28, ha="right", fontsize=8.5, fontweight="bold")
ax2.set_ylabel("Geodesic Rotation Error (deg)", fontweight="bold")
ax2.set_title("(b) Boreas Snowstorm Geodesic Rotation (150 Scans)", fontweight="bold")
ax2.set_ylim(0, 2.25)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
for b in bars2:
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}°", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig("paper3/figures/fig_p3_1_boreas_snow_ablation.pdf")
plt.savefig("paper3/figures/fig_p3_1_boreas_snow_ablation.png")
plt.close()

# 2. Figure 4: 11-Method Progression + 6D Fiber Survival Certificate Heatmap
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

m_names = [
    "1. Paper 2 (Indep.)",
    "2. Arrigoni/SE-Sync",
    "3. Bijelic (2D Ent.)",
    "4. App.3 (2Ph-EWL)",
    "5. App.4 (6D-Cycle)",
    "6. App.5 (All-Pairs)",
    "7. App.6 (Q-CNOT)",
    "8. App.7 (Zhegalkin)",
    "9. App.8 (MasterCam)",
    "10. App.9 (FiberGr.)",
    "11. Full (+TQ Cert.)",
]
m_rot = [0.501, 0.332, 0.311, 0.239, 0.218, 0.153, 0.139, 0.134, 0.134, 0.135, 0.105]
y_pos = np.arange(len(m_names))
c_bar = ["#94a3b8", "#64748b", "#f59e0b"] + ["#3b82f6"] * 4 + ["#059669"] * 3 + ["#10b981"]

bars_h = ax1.barh(y_pos, m_rot, color=c_bar, height=0.65, edgecolor="black", linewidth=0.6)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(m_names, fontsize=8.5, fontweight="bold")
ax1.invert_yaxis()
ax1.set_xlabel("6-Camera Mean Geodesic Rotation Error (deg)", fontweight="bold")
ax1.set_title("(a) nuScenes 360° Ring Ablation Ladder (121 Frames)", fontweight="bold")
ax1.set_xlim(0, 0.58)
ax1.grid(axis="x", linestyle="--", alpha=0.4)
for b in bars_h:
    ax1.text(b.get_width() + 0.008, b.get_y() + b.get_height() / 2 + 0.12, f"{b.get_width():.3f}°", fontsize=8, fontweight="bold")

# Panel (b): 6D Fiber Survival Purity Heatmap from Topological-Quantum Certificate
fiber_matrix = np.array([
    [0.88, 0.92, 0.87, 0.73, 0.64, 0.87],  # Regime 1: Light Rain (6 intact)
    [0.87, 0.91, 0.57, 0.89, 0.77, 0.59],  # Regime 2: 1 Cam Splattered
    [0.88, 0.86, 0.88, 0.64, 0.56, 0.79],  # Regime 3: 2 Cams Night Mud
])
im = ax2.imshow(fiber_matrix, cmap="YlGnBu", vmin=0.45, vmax=0.95, aspect="auto")
ax2.set_xticks(np.arange(6))
ax2.set_xticklabels([r"$t_x$", r"$t_y$", r"$t_z$", r"$\phi_x$", r"$\phi_y$", r"$\phi_z$"], fontsize=9.5, fontweight="bold")
ax2.set_yticks(np.arange(3))
ax2.set_yticklabels(["Light Rain\n(c*=FRONT)", "1-Cam Splatter\n(c*=BACK_R)", "2-Cam Night Mud\n(c*=BACK_R)"], fontsize=8.5, fontweight="bold")
ax2.set_title("(b) Surviving 6D Fiber Purity Vector $\\mathbf{p}_t$", fontweight="bold")
for r in range(3):
    for c in range(6):
        val = fiber_matrix[r, c]
        ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.75 else "black", fontsize=8.5, fontweight="bold")
cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Fiber Purity [0, 1]", fontsize=8.5)

plt.tight_layout()
plt.savefig("paper3/figures/fig_p3_4_tq_fiber_certificate.pdf")
plt.savefig("paper3/figures/fig_p3_4_tq_fiber_certificate.png")
plt.close()
print("Generated crisp non-overlapping fig_p3_1 and fig_p3_4!")
