import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("paper2/figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
})

print("Generating Fig P2-4 (Highway Pareto)...")

# Pareto Figure generation
fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=300)
pts = [
    (14.68, 3.303, "LCCNet Baseline", "#8d99ae", "s", 55),
    (11.94, 3.241, "Laplace-GN SE(3)", "#6c757d", "^", 60),
    (2.88, 2.249, "Invariant RTS", "#4ea8de", "d", 60),
    (2.70, 2.349, "NegCtrl: Scalar SU(2)", "#f4a261", "v", 60),
    (2.61, 1.498, "Paper 1 SOTA (v1.0.0)", "#2b5c8f", "o", 65),
    (2.60, 1.471, "Paper 2 Q4_final (Ours)", "#e63946", "*", 175),
]

for tx, gr, lbl, col, mk, sz in pts:
    ax.scatter(
        [tx], [gr], color=col, marker=mk, s=sz,
        edgecolors="black" if mk == "*" else "none",
        linewidths=0.6, zorder=10 if mk == "*" else 4, label=lbl,
    )

ax.annotate(
    "New Pareto Optimum\n(2.60 cm, 1.471°)",
    xy=(2.68, 1.471), xytext=(5.5, 1.52),
    arrowprops=dict(arrowstyle="->", color="#e63946", lw=1.1),
    fontsize=7.2, fontweight="bold", color="#9e1c26",
)
ax.set_xlim(1.8, 15.8)
ax.set_ylim(1.30, 3.55)
ax.set_xlabel("Translation MAE (cm)")
ax.set_ylabel("Geodesic Rotation Error (deg)")
ax.set_title("Highway Pareto Frontier (KITTI Seq 01)", fontweight="bold")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="lower right", framealpha=0.95)
plt.tight_layout()
plt.savefig("paper2/figures/fig_p2_4_highway_pareto.pdf")
plt.savefig("paper2/figures/fig_p2_4_highway_pareto.png")
plt.close()
print("Fig P2-4 saved.")

