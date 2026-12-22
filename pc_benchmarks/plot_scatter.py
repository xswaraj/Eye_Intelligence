import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RESULTS_DIR = "results"
preds = pd.read_csv(os.path.join(RESULTS_DIR, "raw_predictions.csv"))
feats = pd.read_csv(os.path.join(RESULTS_DIR, "extracted_features.csv"))

SW = float(feats["screen_w"].iloc[0])
SH = float(feats["screen_h"].iloc[0])

panels = [
    ("top_bright_noglasses", "L2CS_ResNet50_Poly2", "Best Case: Top + Bright + No Glasses\n(L2CS_Poly2)"),
    ("bottom_dark_glasses", "L2CS_ResNet50_Poly2", "Lighting/Glare Collapse: Bottom + Dark + Glasses\n(L2CS_Poly2)"),
    ("bottom_dark_glasses", "Hybrid_L2CS_MP_Fusion", "Hybrid Rescue: Bottom + Dark + Glasses\n(Hybrid_L2CS_MP_Fusion)"),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
cmap = matplotlib.colormaps["tab10"]

for ax, (cond, model, title) in zip(axes, panels):
    sub = preds[(preds["condition"] == cond) & (preds["model"] == model)]
    mean_deg = sub["err_deg"].mean()
    mean_px = sub["err_px"].mean()

    # Draw monitor boundary
    rect = patches.Rectangle((0, 0), SW, SH, linewidth=1.5, edgecolor="black", facecolor="#f9f9f9", linestyle="--", zorder=1)
    ax.add_patch(rect)

    for idx, (pid, grp) in enumerate(sub.groupby("point_id")):
        color = cmap(idx % 9)
        tx, ty = grp["target_x"].iloc[0], grp["target_y"].iloc[0]
        mx, my = grp["pred_x"].mean(), grp["pred_y"].mean()

        # Raw frame predictions
        ax.scatter(grp["pred_x"], grp["pred_y"], color=color, alpha=0.35, s=18, zorder=2)
        # Error vector from true target to predicted centroid
        ax.plot([tx, mx], [ty, my], color=color, linewidth=1.5, linestyle="-", alpha=0.85, zorder=3)
        # Predicted centroid
        ax.scatter([mx], [my], color=color, edgecolor="black", s=65, marker="o", zorder=4)
        # Ground-truth target
        ax.scatter([tx], [ty], color="black", s=95, marker="X", zorder=5)

    ax.set_title(f"{title}\nMean Error: {mean_deg:.2f}° ({mean_px:.0f} px)", fontsize=11, fontweight="bold")
    ax.set_xlim(-SW * 0.15, SW * 1.15)
    ax.set_ylim(SH * 1.15, -SH * 0.15)  # Inverted Y-axis to match screen coordinates
    ax.set_xlabel("Screen X (px)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.4)

axes[0].set_ylabel("Screen Y (px)")

# Shared legend
legend_elements = [
    plt.Line2D([0], [0], marker="X", color="w", label="True Target (9 Test Points)", markerfacecolor="black", markersize=9),
    plt.Line2D([0], [0], marker="o", color="w", label="Predicted Mean per Target", markerfacecolor="gray", markeredgecolor="black", markersize=8),
    plt.Line2D([0], [0], marker="o", color="w", label="Individual Frame Predictions", markerfacecolor="gray", alpha=0.4, markersize=6),
    plt.Line2D([0], [0], color="black", linestyle="--", label=f"Display Boundary ({int(SW)}x{int(SH)})"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True)

plt.tight_layout(rect=[0, 0.05, 1, 1])
out_path = os.path.join(RESULTS_DIR, "spatial_gaze_scatter.png")
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved {out_path}")