import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RESULTS_DIR = "results"
preds = pd.read_csv(os.path.join(RESULTS_DIR, "raw_predictions.csv"))
feats = pd.read_csv(os.path.join(RESULTS_DIR, "extracted_features.csv"))

SW = float(feats["screen_w"].iloc[0])
SH = float(feats["screen_h"].iloc[0])

MODELS = [
    "MP_Iris_Linear",
    "MP_Iris_HeadPose_Poly2",
    "L2CS_ResNet50_Linear",
    "L2CS_ResNet50_Poly2",
    "Hybrid_L2CS_MP_Fusion",
]

TARGET_CONDITIONS = [
    ("top_bright_noglasses", "All 5 Models — Top + Bright + No Glasses (Best Case)"),
    ("bottom_dark_glasses", "All 5 Models — Bottom + Dark + Glasses (Worst Case)"),
]

cmap = matplotlib.colormaps["tab10"]

for cond, suptitle in TARGET_CONDITIONS:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_flat = axes.flatten()

    for ax, model in zip(axes_flat[:5], MODELS):
        sub = preds[(preds["condition"] == cond) & (preds["model"] == model)]
        mean_deg = sub["err_deg"].mean()
        mean_px = sub["err_px"].mean()

        rect = patches.Rectangle((0, 0), SW, SH, linewidth=1.5, edgecolor="black", facecolor="#f9f9f9", linestyle="--", zorder=1)
        ax.add_patch(rect)

        for idx, (pid, grp) in enumerate(sub.groupby("point_id")):
            color = cmap(idx % 9)
            tx, ty = grp["target_x"].iloc[0], grp["target_y"].iloc[0]
            mx, my = grp["pred_x"].mean(), grp["pred_y"].mean()

            ax.scatter(grp["pred_x"], grp["pred_y"], color=color, alpha=0.35, s=16, zorder=2)
            ax.plot([tx, mx], [ty, my], color=color, linewidth=1.5, alpha=0.85, zorder=3)
            ax.scatter([mx], [my], color=color, edgecolor="black", s=60, marker="o", zorder=4)
            ax.scatter([tx], [ty], color="black", s=85, marker="X", zorder=5)

        ax.set_title(f"{model}\nMean Error: {mean_deg:.2f}° ({mean_px:.0f} px)", fontsize=11, fontweight="bold")
        ax.set_xlim(-SW * 0.15, SW * 1.15)
        ax.set_ylim(SH * 1.15, -SH * 0.15)
        ax.set_xlabel("Screen X (px)")
        ax.set_ylabel("Screen Y (px)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.4)

    # Put legend cleanly in the 6th panel
    ax_leg = axes_flat[5]
    ax_leg.axis("off")
    legend_elements = [
        plt.Line2D([0], [0], marker="X", color="w", label="True Target (9 Test Points)", markerfacecolor="black", markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label="Predicted Mean per Target", markerfacecolor="gray", markeredgecolor="black", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="Individual Frame Predictions", markerfacecolor="gray", alpha=0.4, markersize=7),
        plt.Line2D([0], [0], color="black", linestyle="--", label=f"Display Boundary ({int(SW)}x{int(SH)})"),
    ]
    ax_leg.legend(handles=legend_elements, loc="center", fontsize=11, frameon=True, title="Legend", title_fontsize=12)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(RESULTS_DIR, f"scatter_5models_{cond}.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")