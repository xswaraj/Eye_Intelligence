import os
import time
import warnings
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from safetensors.torch import load_file
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

warnings.filterwarnings("ignore")

# --- Experiment Constants (ASUS Vivobook 16X 16-inch, 16:10, 60 cm viewing distance) ---
SESSIONS_DIR = "sessions"
RESULTS_DIR = "results"
WEIGHTS_PATH = "l2cs_gaze360_resnet50.safetensors"
LANDMARKER_PATH = "face_landmarker.task"

CONDITIONS = [
    "top_bright_noglasses",
    "top_bright_glasses",
    "top_dark_noglasses",
    "top_dark_glasses",
    "bottom_bright_noglasses",
    "bottom_bright_glasses",
    "bottom_dark_noglasses",
    "bottom_dark_glasses",
]

DISTANCE_CM = 60.0
# 16-inch 16:10 display physical dimensions: 34.47 cm (W) x 21.54 cm (H)
SCREEN_W_CM = 34.47
SCREEN_H_CM = 21.54


class L2CS(models.resnet.ResNet):
    def __init__(self, num_bins=90):
        super().__init__(models.resnet.Bottleneck, [3, 4, 6, 3])
        self.fc_yaw_gaze = nn.Linear(512 * 4, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * 4, num_bins)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)


def extract_mp_features(lm):
    """Extract normalized iris offsets + coarse head-pose geometry from MediaPipe 478 landmarks."""
    r_out, r_in = np.array([lm[33].x, lm[33].y]), np.array([lm[133].x, lm[133].y])
    l_in, l_out = np.array([lm[362].x, lm[362].y]), np.array([lm[263].x, lm[263].y])

    r_top, r_bot = np.array([lm[159].x, lm[159].y]), np.array([lm[145].x, lm[145].y])
    l_top, l_bot = np.array([lm[386].x, lm[386].y]), np.array([lm[374].x, lm[374].y])

    if len(lm) >= 478:
        r_iris = np.array([lm[468].x, lm[468].y])
        l_iris = np.array([lm[473].x, lm[473].y])
    else:
        r_iris = 0.5 * (r_out + r_in)
        l_iris = 0.5 * (l_in + l_out)

    r_w = max(np.linalg.norm(r_in - r_out), 1e-5)
    l_w = max(np.linalg.norm(l_out - l_in), 1e-5)
    r_h = max(np.linalg.norm(r_bot - r_top), 1e-5)
    l_h = max(np.linalg.norm(l_bot - l_top), 1e-5)

    r_center = 0.5 * (r_out + r_in)
    l_center = 0.5 * (l_in + l_out)
    r_vcenter = 0.5 * (r_top + r_bot)
    l_vcenter = 0.5 * (l_top + l_bot)

    rx_norm = (r_iris[0] - r_center[0]) / r_w
    lx_norm = (l_iris[0] - l_center[0]) / l_w
    ry_norm = (r_iris[1] - r_vcenter[1]) / r_h
    ly_norm = (l_iris[1] - l_vcenter[1]) / l_h

    nose = np.array([lm[1].x, lm[1].y])
    eye_mid = 0.5 * (r_center + l_center)
    iod = max(np.linalg.norm(l_center - r_center), 1e-5)
    head_dx = (nose[0] - eye_mid[0]) / iod
    head_dy = (nose[1] - eye_mid[1]) / iod

    return np.array([
        0.5 * (rx_norm + lx_norm),
        0.5 * (ry_norm + ly_norm),
        rx_norm,
        lx_norm,
        ry_norm,
        ly_norm,
        head_dx,
        head_dy,
        iod,
    ], dtype=np.float64)


def px_to_deg(pred_xy, true_xy, screen_w, screen_h):
    dx_cm = (pred_xy[:, 0] - true_xy[:, 0]) * (SCREEN_W_CM / screen_w)
    dy_cm = (pred_xy[:, 1] - true_xy[:, 1]) * (SCREEN_H_CM / screen_h)
    err_cm = np.sqrt(dx_cm ** 2 + dy_cm ** 2)
    err_deg = np.degrees(np.arctan2(err_cm, DISTANCE_CM))
    err_px = np.sqrt((pred_xy[:, 0] - true_xy[:, 0]) ** 2 + (pred_xy[:, 1] - true_xy[:, 1]) ** 2)
    return err_deg, err_px


def run_feature_extraction(device, l2cs_model, preprocess, idx_tensor):
    all_rows = []
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=LANDMARKER_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for cond in CONDITIONS:
            cond_dir = os.path.join(SESSIONS_DIR, cond)
            video_path = os.path.join(cond_dir, "video.avi")
            meta_path = os.path.join(cond_dir, "frames.csv")

            if not (os.path.exists(video_path) and os.path.exists(meta_path)):
                print(f"[SKIP] Missing files in {cond_dir}")
                continue

            meta = pd.read_csv(meta_path)
            cap = cv2.VideoCapture(video_path)
            total_frames = len(meta)
            print(f"Processing {cond} ({total_frames} frames)...")

            for i, row in meta.iterrows():
                ret, frame = cap.read()
                if not ret:
                    break

                h, w, _ = frame.shape
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                t_mp0 = time.perf_counter()
                res = landmarker.detect(mp_image)
                mp_ms = (time.perf_counter() - t_mp0) * 1000.0

                if not res.face_landmarks:
                    all_rows.append({
                        "condition": cond,
                        "frame_idx": int(row["frame_idx"]),
                        "phase": row["phase"],
                        "point_id": int(row["point_id"]),
                        "target_x": float(row["target_x"]),
                        "target_y": float(row["target_y"]),
                        "screen_w": float(row["screen_w"]),
                        "screen_h": float(row["screen_h"]),
                        "detected": 0,
                        "mp_ms": mp_ms,
                        "l2cs_ms": np.nan,
                    })
                    continue

                lm = res.face_landmarks[0]
                mp_feats = extract_mp_features(lm)

                xs = [p.x * w for p in lm]
                ys = [p.y * h for p in lm]
                x1, x2 = int(min(xs)), int(max(xs))
                y1, y2 = int(min(ys)), int(max(ys))
                px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
                face_crop = rgb[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]

                yaw_deg, pitch_deg, l2cs_ms = np.nan, np.nan, np.nan
                if face_crop.size > 0:
                    t_l0 = time.perf_counter()
                    inp = preprocess(Image.fromarray(face_crop)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        yaw_l, pitch_l = l2cs_model(inp)
                        yaw_deg = (torch.sum(F.softmax(yaw_l, dim=1) * idx_tensor, dim=1) * 4 - 180).item()
                        pitch_deg = (torch.sum(F.softmax(pitch_l, dim=1) * idx_tensor, dim=1) * 4 - 180).item()
                    l2cs_ms = (time.perf_counter() - t_l0) * 1000.0

                rec = {
                    "condition": cond,
                    "frame_idx": int(row["frame_idx"]),
                    "phase": row["phase"],
                    "point_id": int(row["point_id"]),
                    "target_x": float(row["target_x"]),
                    "target_y": float(row["target_y"]),
                    "screen_w": float(row["screen_w"]),
                    "screen_h": float(row["screen_h"]),
                    "detected": 1 if not np.isnan(yaw_deg) else 0,
                    "mp_ms": mp_ms,
                    "l2cs_ms": l2cs_ms,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                }
                for k, val in enumerate(mp_feats):
                    rec[f"mp_f{k}"] = val
                all_rows.append(rec)

            cap.release()

    return pd.DataFrame(all_rows)


def evaluate_models(df):
    pipelines = {
        "MP_Iris_Linear": (
            ["mp_f0", "mp_f1", "mp_f2", "mp_f3", "mp_f4", "mp_f5"],
            lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "mp_only",
        ),
        "MP_Iris_HeadPose_Poly2": (
            [f"mp_f{k}" for k in range(9)],
            lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=10.0)),
            "mp_only",
        ),
        "L2CS_ResNet50_Linear": (
            ["yaw_deg", "pitch_deg"],
            lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "mp_plus_l2cs",
        ),
        "L2CS_ResNet50_Poly2": (
            ["yaw_deg", "pitch_deg"],
            lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=5.0)),
            "mp_plus_l2cs",
        ),
        "Hybrid_L2CS_MP_Fusion": (
            ["yaw_deg", "pitch_deg", "mp_f0", "mp_f1", "mp_f6", "mp_f7"],
            lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=10.0)),
            "mp_plus_l2cs",
        ),
    }

    summary_rows = []
    pred_dfs = []

    for cond in CONDITIONS:
        sub = df[df["condition"] == cond].copy()
        if sub.empty:
            continue

        parts = cond.split("_")
        mount, lighting, eyewear = parts[0], parts[1], parts[2]

        total_test = len(sub[sub["phase"] == "test"])
        valid = sub[sub["detected"] == 1].copy()
        train_df = valid[valid["phase"] == "calib"]
        test_df = valid[valid["phase"] == "test"]

        det_rate = (len(test_df) / max(total_test, 1)) * 100.0
        if len(train_df) < 10 or len(test_df) < 5:
            print(f"[WARN] Insufficient detections for {cond} (train={len(train_df)}, test={len(test_df)})")
            continue

        y_train = train_df[["target_x", "target_y"]].values
        y_test = test_df[["target_x", "target_y"]].values
        sw = float(test_df["screen_w"].iloc[0])
        sh = float(test_df["screen_h"].iloc[0])

        for model_name, (feat_cols, builder, lat_type) in pipelines.items():
            reg = builder()
            reg.fit(train_df[feat_cols].values, y_train)
            preds = reg.predict(test_df[feat_cols].values)

            err_deg, err_px = px_to_deg(preds, y_test, sw, sh)
            lat_ms = (
                test_df["mp_ms"].mean()
                if lat_type == "mp_only"
                else (test_df["mp_ms"] + test_df["l2cs_ms"]).mean()
            )

            summary_rows.append({
                "condition": cond,
                "mount": mount,
                "lighting": lighting,
                "eyewear": eyewear,
                "model": model_name,
                "mean_err_deg": round(float(np.mean(err_deg)), 3),
                "median_err_deg": round(float(np.median(err_deg)), 3),
                "std_err_deg": round(float(np.std(err_deg)), 3),
                "mean_err_px": round(float(np.mean(err_px)), 1),
                "detection_rate_pct": round(det_rate, 1),
                "latency_ms": round(float(lat_ms), 2),
                "fps": round(1000.0 / max(float(lat_ms), 1e-3), 1),
            })

            tmp = test_df[["condition", "point_id", "target_x", "target_y"]].copy()
            tmp["model"] = model_name
            tmp["pred_x"] = preds[:, 0]
            tmp["pred_y"] = preds[:, 1]
            tmp["err_deg"] = err_deg
            tmp["err_px"] = err_px
            pred_dfs.append(tmp)

    return pd.DataFrame(summary_rows), pd.concat(pred_dfs, ignore_index=True)


def generate_plots(summary_df):
    pivot = summary_df.pivot(index="condition", columns="model", values="mean_err_deg").reindex(CONDITIONS)
    ax = pivot.plot(kind="bar", figsize=(14, 6), width=0.8)
    ax.set_title("Mean Angular Gaze Error (Degrees) Across 8 Benchmark Conditions (60 cm)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Angular Error (degrees) — Lower is Better", fontsize=11)
    ax.set_xlabel("Experimental Condition", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Model / Calibration", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "angular_error_by_condition.png"), dpi=200)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    factors = [("mount", "Camera Mount (Top vs Bottom)"),
               ("lighting", "Room Lighting (Bright vs Dark)"),
               ("eyewear", "Eyewear (No Glasses vs Glasses)")]

    for ax, (col, title) in zip(axes, factors):
        grp = summary_df.groupby([col, "model"])["mean_err_deg"].mean().unstack()
        grp.plot(kind="bar", ax=ax, legend=False, width=0.75)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.tick_params(axis="x", rotation=0)

    axes[0].set_ylabel("Mean Angular Error (degrees)", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "factor_breakdown.png"), dpi=200, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running offline evaluation on device: {device} | Viewing distance: {DISTANCE_CM} cm")

    l2cs_model = L2CS(num_bins=90).to(device)
    l2cs_model.load_state_dict(load_file(WEIGHTS_PATH), strict=False)
    l2cs_model.eval()

    idx_tensor = torch.arange(90, dtype=torch.float32, device=device)
    preprocess = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    raw_df = run_feature_extraction(device, l2cs_model, preprocess, idx_tensor)
    raw_df.to_csv(os.path.join(RESULTS_DIR, "extracted_features.csv"), index=False)

    summary_df, preds_df = evaluate_models(raw_df)
    summary_path = os.path.join(RESULTS_DIR, "benchmark_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    preds_df.to_csv(os.path.join(RESULTS_DIR, "raw_predictions.csv"), index=False)

    generate_plots(summary_df)

    print("\n=== OVERALL MODEL RANKING (AVERAGED ACROSS ALL 8 CONDITIONS) ===")
    overall = (
        summary_df.groupby("model")[["mean_err_deg", "median_err_deg", "mean_err_px", "detection_rate_pct", "latency_ms", "fps"]]
        .mean()
        .round(2)
        .sort_values("mean_err_deg")
    )
    print(overall.to_string())
    print(f"\nSaved full metrics & plots to ./{RESULTS_DIR}/")


if __name__ == "__main__":
    main()