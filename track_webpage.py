import os
import json
import time
import ctypes
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

IMAGE_PATH = "bse_page.png"
MODEL_PATH = "face_landmarker.task"
OUT_DIR = os.path.join("results", "webpage_tracking")
AOI_FILE = os.path.join(OUT_DIR, "aois.json")

CALIB_SETTLE_SEC = 0.5
CALIB_SAMPLE_SEC = 1.0
READ_SEC_PER_AOI = 3.5
TRANSITION_SKIP_SEC = 0.6
EMA_ALPHA = 0.35
AOI_MARGIN_PX = 85

os.makedirs(OUT_DIR, exist_ok=True)

try:
    ctypes.windll.user32.SetProcessDPIAware()
    SCREEN_W = ctypes.windll.user32.GetSystemMetrics(0)
    SCREEN_H = ctypes.windll.user32.GetSystemMetrics(1)
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1200


def init_landmarker():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing {MODEL_PATH} in project folder.")
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


def extract_features(landmarker, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_img)
    if not res.face_landmarks:
        return None

    lm = res.face_landmarks[0]

    def eye_ratio(iris_idx, left_idx, right_idx):
        ix, iy = lm[iris_idx].x, lm[iris_idx].y
        lx, ly = lm[left_idx].x, lm[left_idx].y
        rx, ry = lm[right_idx].x, lm[right_idx].y
        dx, dy = rx - lx, ry - ly
        w = max(np.hypot(dx, dy), 1e-5)
        ux, uy = dx / w, dy / w
        cx, cy = 0.5 * (lx + rx), 0.5 * (ly + ry)
        vx, vy = ix - cx, iy - cy
        return (vx * ux + vy * uy) / w, (-vx * uy + vy * ux) / w

    l_rx, l_ry = eye_ratio(468, 33, 133)
    r_rx, r_ry = eye_ratio(473, 362, 263)
    return np.array([l_rx, l_ry, r_rx, r_ry], dtype=np.float64) * 10.0


def find_working_camera(landmarker):
    print("Scanning cameras for live face detection...")
    for backend in [None, cv2.CAP_DSHOW]:
        for idx in [2, 0, 1, 3]:
            cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            for _ in range(25):
                ret, frame = cap.read()
                if ret and frame is not None and extract_features(landmarker, frame) is not None:
                    print(f"Connected to working camera index {idx}.")
                    return cap
            cap.release()
    raise RuntimeError("No camera detected a face. Check that the top-bezel webcam privacy shutter is open.")


def build_default_aois():
    specs = [
        ("Top_Left_Ticker", 0.06, 0.08, 0.22, 0.16),
        ("Top_Right_Indices", 0.70, 0.08, 0.22, 0.16),
        ("Center_Summary", 0.38, 0.41, 0.24, 0.16),
        ("Bottom_Left_Chart", 0.08, 0.72, 0.24, 0.18),
        ("Bottom_Right_Table", 0.68, 0.72, 0.24, 0.18),
    ]
    aois = [
        {
            "id": i,
            "name": name,
            "x": int(SCREEN_W * rx),
            "y": int(SCREEN_H * ry),
            "w": int(SCREEN_W * rw),
            "h": int(SCREEN_H * rh),
        }
        for i, (name, rx, ry, rw, rh) in enumerate(specs, start=1)
    ]
    with open(AOI_FILE, "w", encoding="utf-8") as f:
        json.dump(aois, f, indent=2)
    return aois


def run_calibration(cap, landmarker, win_name):
    xs = [int(SCREEN_W * 0.10), int(SCREEN_W * 0.50), int(SCREEN_W * 0.90)]
    ys = [int(SCREEN_H * 0.10), int(SCREEN_H * 0.50), int(SCREEN_H * 0.90)]
    points = [(x, y) for y in ys for x in xs]
    X_feats, Y_targets = [], []

    while True:
        ret, frame = cap.read()
        feat = extract_features(landmarker, frame) if ret else None
        canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
        if ret and frame is not None:
            canvas[20:155, SCREEN_W - 260:SCREEN_W - 20] = cv2.resize(frame, (240, 135))
        status = "FACE DETECTED - Press SPACE to start" if feat is not None else "NO FACE - Center yourself in camera"
        color = (0, 255, 120) if feat is not None else (0, 0, 255)
        cv2.putText(canvas, "QUICK CALIBRATION (13s): Follow each green dot.",
                    (SCREEN_W // 2 - 380, SCREEN_H // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
        cv2.putText(canvas, status, (SCREEN_W // 2 - 310, SCREEN_H // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow(win_name, canvas)
        k = cv2.waitKey(10) & 0xFF
        if k == 32 and feat is not None:
            break
        if k == 27:
            return None

    for idx, (tx, ty) in enumerate(points, start=1):
        valid_time = 0.0
        last_t = time.time()
        while True:
            now = time.time()
            dt = now - last_t
            last_t = now

            ret, frame = cap.read()
            if not ret:
                continue

            feat = extract_features(landmarker, frame)
            if feat is not None:
                valid_time += dt

            canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
            dot_col = (0, 220, 255) if valid_time < CALIB_SETTLE_SEC else (0, 255, 0)
            cv2.circle(canvas, (tx, ty), 18, dot_col, -1)
            cv2.circle(canvas, (tx, ty), 4, (0, 0, 0), -1)

            st = "Face: OK" if feat is not None else "PAUSED (No face)"
            cv2.putText(canvas, f"Dot {idx}/9  |  {st}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0) if feat is not None else (0, 0, 255), 2)
            cv2.imshow(win_name, canvas)

            if cv2.waitKey(1) & 0xFF == 27:
                return None

            if valid_time >= CALIB_SETTLE_SEC and feat is not None:
                X_feats.append(feat)
                Y_targets.append([tx, ty])

            if valid_time >= CALIB_SETTLE_SEC + CALIB_SAMPLE_SEC:
                break

    X = np.array(X_feats)
    Y = np.array(Y_targets)
    model_x = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)).fit(X, Y[:, 0])
    model_y = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)).fit(X, Y[:, 1])
    print(f"Calibration complete using {len(X)} frames.")
    return model_x, model_y


def run_webpage_tracking(cap, landmarker, model_x, model_y, page_img, aois, win_name):
    intro = page_img.copy()
    overlay = intro.copy()
    cv2.rectangle(overlay, (0, 0), (SCREEN_W, SCREEN_H), (0, 0, 0), -1)
    intro = cv2.addWeighted(overlay, 0.65, intro, 0.35, 0)
    cv2.putText(intro, "WEBPAGE TEST (17s): Look inside each green box.",
                (SCREEN_W // 2 - 410, SCREEN_H // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(intro, "Press SPACE to begin (ESC to quit)",
                (SCREEN_W // 2 - 260, SCREEN_H // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
    cv2.imshow(win_name, intro)
    while True:
        k = cv2.waitKey(10) & 0xFF
        if k == 32:
            break
        if k == 27:
            return []

    records = []
    smooth_x, smooth_y = None, None
    t_global = time.time()

    for aoi in aois:
        t_start = time.time()
        ax, ay, aw, ah = aoi["x"], aoi["y"], aoi["w"], aoi["h"]

        while True:
            elapsed = time.time() - t_start
            if elapsed >= READ_SEC_PER_AOI:
                break

            ret, frame = cap.read()
            if not ret:
                continue

            feat = extract_features(landmarker, frame)
            if feat is not None:
                px = float(np.clip(model_x.predict(feat.reshape(1, -1))[0], 0, SCREEN_W - 1))
                py = float(np.clip(model_y.predict(feat.reshape(1, -1))[0], 0, SCREEN_H - 1))

                if smooth_x is None:
                    smooth_x, smooth_y = px, py
                else:
                    smooth_x = EMA_ALPHA * px + (1 - EMA_ALPHA) * smooth_x
                    smooth_y = EMA_ALPHA * py + (1 - EMA_ALPHA) * smooth_y

                if elapsed >= TRANSITION_SKIP_SEC:
                    hit = int(
                        (ax - AOI_MARGIN_PX <= smooth_x <= ax + aw + AOI_MARGIN_PX)
                        and (ay - AOI_MARGIN_PX <= smooth_y <= ay + ah + AOI_MARGIN_PX)
                    )
                    records.append({
                        "timestamp": round(time.time() - t_global, 3),
                        "aoi_id": aoi["id"],
                        "aoi_name": aoi["name"],
                        "pred_x": round(smooth_x, 1),
                        "pred_y": round(smooth_y, 1),
                        "in_target_aoi": hit,
                    })

            disp = page_img.copy()
            cv2.rectangle(disp, (ax, ay), (ax + aw, ay + ah), (0, 255, 0), 3)
            remaining = max(0.0, READ_SEC_PER_AOI - elapsed)
            banner = f"READ {aoi['name']} ({aoi['id']}/{len(aois)}) | {remaining:.1f}s"
            cv2.rectangle(disp, (20, 15), (520, 60), (0, 0, 0), -1)
            cv2.putText(disp, banner, (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win_name, disp)

            if cv2.waitKey(1) & 0xFF == 27:
                return records

    return records


def save_outputs(page_img, aois, records):
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT_DIR, "webpage_gaze_log.csv"), index=False)

    summary_rows = []
    for aoi in aois:
        sub = df[df["aoi_id"] == aoi["id"]]
        n = len(sub)
        hit_rate = (sub["in_target_aoi"].mean() * 100.0) if n > 0 else 0.0
        summary_rows.append({"aoi_id": aoi["id"], "aoi_name": aoi["name"], "frames": n, "hit_rate_pct": round(hit_rate, 2)})
    overall_acc = df["in_target_aoi"].mean() * 100.0 if len(df) > 0 else 0.0
    summary_rows.append({"aoi_id": "ALL", "aoi_name": "OVERALL", "frames": len(df), "hit_rate_pct": round(overall_acc, 2)})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUT_DIR, "aoi_accuracy_summary.csv"), index=False)
    print("\n--- AOI HIT-RATE SUMMARY ---")
    print(summary_df.to_string(index=False))

    heat = np.zeros((SCREEN_H, SCREEN_W), dtype=np.float32)
    for _, r in df.iterrows():
        cv2.circle(heat, (int(r["pred_x"]), int(r["pred_y"])), 35, 1.0, -1)
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=45, sigmaY=45)
    heat = (heat / heat.max() * 255).astype(np.uint8) if heat.max() > 0 else heat.astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    heatmap_img = page_img.copy()
    mask = heat > 20
    heatmap_img[mask] = cv2.addWeighted(page_img[mask], 0.45, heat_color[mask], 0.55, 0)
    for aoi in aois:
        cv2.rectangle(heatmap_img, (aoi["x"], aoi["y"]), (aoi["x"] + aoi["w"], aoi["y"] + aoi["h"]), (255, 255, 255), 2)
    cv2.imwrite(os.path.join(OUT_DIR, "webpage_heatmap.png"), heatmap_img)

    scan_img = page_img.copy()
    centers = []
    for aoi in aois:
        ax, ay, aw, ah = aoi["x"], aoi["y"], aoi["w"], aoi["h"]
        sub = df[df["aoi_id"] == aoi["id"]]
        hr = (sub["in_target_aoi"].mean() * 100.0) if len(sub) > 0 else 0.0

        cv2.rectangle(scan_img, (ax, ay), (ax + aw, ay + ah), (0, 180, 0), 2)
        cv2.rectangle(scan_img, (ax, max(0, ay - 28)), (ax + 245, ay), (0, 120, 0), -1)
        cv2.putText(scan_img, f"{aoi['name']}: {hr:.1f}%", (ax + 6, max(18, ay - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if len(sub) > 0:
            for _, r in sub.iterrows():
                cv2.circle(scan_img, (int(r["pred_x"]), int(r["pred_y"])), 3, (0, 165, 255), -1)
            mx, my = int(sub["pred_x"].mean()), int(sub["pred_y"].mean())
            centers.append((aoi["id"], mx, my))

    for i in range(len(centers) - 1):
        cv2.arrowedLine(scan_img, (centers[i][1], centers[i][2]), (centers[i + 1][1], centers[i + 1][2]),
                        (255, 50, 50), 3, tipLength=0.04)
    for aid, mx, my in centers:
        cv2.circle(scan_img, (mx, my), 20, (255, 50, 50), -1)
        cv2.circle(scan_img, (mx, my), 20, (255, 255, 255), 2)
        cv2.putText(scan_img, str(aid), (mx - 8, my + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    cv2.imwrite(os.path.join(OUT_DIR, "webpage_scanpath.png"), scan_img)
    print(f"\nSaved outputs to {OUT_DIR}/")


def main():
    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(f"'{IMAGE_PATH}' not found in this folder.")

    page_img = cv2.resize(cv2.imread(IMAGE_PATH), (SCREEN_W, SCREEN_H))
    aois = build_default_aois()
    landmarker = init_landmarker()
    cap = find_working_camera(landmarker)

    win_name = "BSE Webpage Gaze Tracker"
    cv2.namedWindow(win_name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        calib = run_calibration(cap, landmarker, win_name)
        if calib is None:
            print("Calibration cancelled.")
            return
        model_x, model_y = calib
        records = run_webpage_tracking(cap, landmarker, model_x, model_y, page_img, aois, win_name)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if records:
        save_outputs(page_img, aois, records)
    else:
        print("No gaze records captured.")


if __name__ == "__main__":
    main()
