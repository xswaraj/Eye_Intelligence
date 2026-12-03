import ctypes
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from safetensors.torch import load_file
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. Session Inputs ---
condition = input("Enter condition tag (e.g. top_bright_noglasses): ").strip() or "test"
distance_cm = float(input("Enter eye-to-screen distance in cm (e.g. 55): ").strip() or "55")

# Get exact Windows screen resolution
user32 = ctypes.windll.user32
user32.SetProcessDPIAware()
SCREEN_W, SCREEN_H = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

# 9 target bubbles (3x3 grid covering corners, edges, center)
margin_x, margin_y = int(SCREEN_W * 0.08), int(SCREEN_H * 0.10)
xs_grid = [margin_x, SCREEN_W // 2, SCREEN_W - margin_x]
ys_grid = [margin_y, SCREEN_H // 2, SCREEN_H - margin_y]
targets = [(x, y) for y in ys_grid for x in xs_grid]

# --- 2. Load L2CS-Net ---
class L2CS(models.resnet.ResNet):
    def __init__(self, num_bins=90):
        super().__init__(models.resnet.Bottleneck, [3, 4, 6, 3])
        self.fc_yaw_gaze = nn.Linear(512 * 4, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * 4, num_bins)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.avgpool(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        x = torch.flatten(x, 1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = L2CS(num_bins=90).to(device)
model.load_state_dict(load_file("l2cs_gaze360_resnet50.safetensors"), strict=False)
model.eval()

idx_tensor = torch.arange(90, dtype=torch.float32, device=device)
preprocess = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- 3. Fullscreen 9-Bubble Loop ---
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
win_name = "9-Bubble Calibration (Press Q to abort)"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

records = []
last_ts = -1
SETTLE_SEC = 1.0   # Time to move your eyes to the new bubble
RECORD_SEC = 2.0   # Time to record gaze on that bubble

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    for idx, (tx, ty) in enumerate(targets):
        start_t = time.time()
        while True:
            elapsed = time.time() - start_t
            if elapsed >= SETTLE_SEC + RECORD_SEC:
                break

            ret, frame = cap.read()
            if not ret:
                break

            # Draw fullscreen canvas + bubble
            canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
            is_recording = elapsed >= SETTLE_SEC
            color = (0, 255, 0) if is_recording else (0, 200, 255)  # Yellow = look here, Green = recording
            cv2.circle(canvas, (tx, ty), 22, color, -1)
            cv2.circle(canvas, (tx, ty), 5, (0, 0, 0), -1)
            cv2.putText(canvas, f"Bubble {idx + 1}/9 | {'RECORDING' if is_recording else 'LOOK AT DOT'}",
                        (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imshow(win_name, canvas)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                raise SystemExit("Aborted by user.")

            if not is_recording:
                continue

            # Run gaze inference during recording window
            t0 = time.perf_counter()
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int(time.monotonic() * 1000)
            ts = ts if ts > last_ts else last_ts + 1
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                xs = [p.x * w for p in lm]
                ys = [p.y * h for p in lm]
                x1, x2 = int(min(xs)), int(max(xs))
                y1, y2 = int(min(ys)), int(max(ys))
                px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
                face_crop = rgb[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]

                if face_crop.size > 0:
                    inp = preprocess(Image.fromarray(face_crop)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        yaw_l, pitch_l = model(inp)
                        yaw = (torch.sum(F.softmax(yaw_l, dim=1) * idx_tensor, dim=1) * 4 - 180).item()
                        pitch = (torch.sum(F.softmax(pitch_l, dim=1) * idx_tensor, dim=1) * 4 - 180).item()

                    latency_ms = (time.perf_counter() - t0) * 1000
                    records.append({
                        "timestamp_ms": int(time.time() * 1000),
                        "condition": condition,
                        "distance_cm": distance_cm,
                        "bubble_id": idx + 1,
                        "target_x": tx,
                        "target_y": ty,
                        "yaw_deg": round(yaw, 3),
                        "pitch_deg": round(pitch, 3),
                        "latency_ms": round(latency_ms, 2)
                    })

cap.release()
cv2.destroyAllWindows()

# --- 4. Save CSV & Compute Baseline Pixel Error ---
df = pd.DataFrame(records)
csv_name = f"gaze_log_{condition}.csv"
df.to_csv(csv_name, index=False)

# Fit simple linear mapping from (yaw, pitch) -> (screen_x, screen_y)
X = np.column_stack([df["yaw_deg"], df["pitch_deg"], np.ones(len(df))])
wx, _, _, _ = np.linalg.lstsq(X, df["target_x"], rcond=None)
wy, _, _, _ = np.linalg.lstsq(X, df["target_y"], rcond=None)
pred_x, pred_y = X @ wx, X @ wy
err_px = np.sqrt((pred_x - df["target_x"])**2 + (pred_y - df["target_y"])**2)

print(f"\nSaved {len(df)} samples to {csv_name}")
print(f"Mean Screen Error: {err_px.mean():.1f} px | Median: {np.median(err_px):.1f} px")
print(f"Avg Inference Latency: {df['latency_ms'].mean():.1f} ms")