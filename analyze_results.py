import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 15.6" 16:9 laptop screen ≈ 34.5 cm wide at 1920 px
SCREEN_WIDTH_CM = 34.5
SCREEN_WIDTH_PX = 1920

def parse_condition(tag):
    parts = tag.replace("gaze_log_", "").replace(".csv", "").split("_")
    placement = parts[0] if len(parts) > 0 else "unknown"
    lighting = parts[1] if len(parts) > 1 else "unknown"
    eyewear = parts[2] if len(parts) > 2 else "unknown"
    return placement, lighting, eyewear

def main():
    files = sorted(glob.glob("gaze_log_*.csv"))
    if not files:
        print("No gaze_log_*.csv files found.")
        return

    cm_per_px = SCREEN_WIDTH_CM / SCREEN_WIDTH_PX
    summary_rows = []
    all_dfs = []

    for f in files:
        df = pd.read_csv(f)
        tag = os.path.basename(f).replace("gaze_log_", "").replace(".csv", "")
        placement, lighting, eyewear = parse_condition(tag)

        # Recompute linear calibration mapping from (yaw_deg, pitch_deg) -> (target_x, target_y)
        if "error_px" not in df.columns:
            if {"pred_x", "pred_y", "target_x", "target_y"}.issubset(df.columns):
                df["error_px"] = np.hypot(df["pred_x"] - df["target_x"], df["pred_y"] - df["target_y"])
            elif {"yaw_deg", "pitch_deg", "target_x", "target_y"}.issubset(df.columns):
                X = np.column_stack([df["yaw_deg"], df["pitch_deg"], np.ones(len(df))])
                wx, _, _, _ = np.linalg.lstsq(X, df["target_x"], rcond=None)
                wy, _, _, _ = np.linalg.lstsq(X, df["target_y"], rcond=None)
                df["pred_x"] = X @ wx
                df["pred_y"] = X @ wy
                df["error_px"] = np.hypot(df["pred_x"] - df["target_x"], df["pred_y"] - df["target_y"])
            else:
                print(f"Skipping {f}: missing required columns ({list(df.columns)}).")
                continue

        dist_cm = float(df["distance_cm"].iloc[0]) if "distance_cm" in df.columns else 55.0
        df["error_cm"] = df["error_px"] * cm_per_px
        df["error_deg"] = np.degrees(np.arctan(df["error_cm"] / dist_cm))
        df["condition_tag"] = tag
        df["placement"] = placement
        df["lighting"] = lighting
        df["eyewear"] = eyewear
        all_dfs.append(df)

        summary_rows.append({
            "Condition": tag,
            "Placement": placement,
            "Lighting": lighting,
            "Eyewear": eyewear,
            "Samples": len(df),
            "Mean_Err_px": round(df["error_px"].mean(), 1),
            "Median_Err_px": round(df["error_px"].median(), 1),
            "Mean_Err_deg": round(df["error_deg"].mean(), 2),
            "Std_Err_deg": round(df["error_deg"].std(), 2),
            "Latency_ms": round(df["latency_ms"].mean(), 1) if "latency_ms" in df.columns else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("Mean_Err_deg")
    summary_df.to_csv("benchmark_summary.csv", index=False)

    print("\n=== EYE INTELLIGENCE BENCHMARK SUMMARY (Sorted by Angular Error) ===")
    print(summary_df.to_string(index=False))
    print("\nSaved table to benchmark_summary.csv")

    # --- Plot 1: Mean Angular Error across all 12 Conditions ---
    plt.figure(figsize=(11, 5))
    colors = ["#2b5c8f" if l == "bright" else "#333333" for l in summary_df["Lighting"]]
    bars = plt.bar(summary_df["Condition"], summary_df["Mean_Err_deg"], color=colors, edgecolor="black")
    plt.ylabel("Mean Angular Error (degrees)")
    plt.title("Webcam Gaze Error by Placement, Lighting & Eyewear (55 cm)")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, summary_df["Mean_Err_deg"]):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}°", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig("condition_comparison.png", dpi=200)
    plt.close()

    # --- Plot 2: 3x3 Spatial Error Heatmap across Screen Regions ---
    full_df = pd.concat(all_dfs, ignore_index=True)
    if {"target_x", "target_y"}.issubset(full_df.columns):
        x_vals = sorted(full_df["target_x"].unique())
        y_vals = sorted(full_df["target_y"].unique())
        x_map = {val: lbl for val, lbl in zip(x_vals, ["Left", "Center", "Right"])}
        y_map = {val: lbl for val, lbl in zip(y_vals, ["Top", "Middle", "Bottom"])}
        full_df["grid_col"] = pd.Categorical(full_df["target_x"].map(x_map), categories=["Left", "Center", "Right"], ordered=True)
        full_df["grid_row"] = pd.Categorical(full_df["target_y"].map(y_map), categories=["Top", "Middle", "Bottom"], ordered=True)
        pivot = full_df.pivot_table(index="grid_row", columns="grid_col", values="error_deg", aggfunc="mean", observed=False)
        
        plt.figure(figsize=(6, 5))
        plt.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
        plt.colorbar(label="Mean Angular Error (degrees)")
        plt.xticks(range(len(pivot.columns)), pivot.columns)
        plt.yticks(range(len(pivot.index)), pivot.index)
        plt.title("3x3 Screen Region Error Heatmap (All 12 Runs)")

        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    plt.text(j, i, f"{val:.2f}°", ha="center", va="center", color="black", fontweight="bold")

        plt.tight_layout()
        plt.savefig("spatial_heatmap.png", dpi=200)
        plt.close()
        print("Saved charts: condition_comparison.png & spatial_heatmap.png")

if __name__ == "__main__":
    main()